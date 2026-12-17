/*
 * slice-bias.cc - slicing + CBF verifier + telemetry bias in ns-3 mmWave (research prototype).
 *
 * One gNB, three slices (A: small-packet/low-latency-like, B: eMBB-like, BE: light background), UEs placed at fixed
 * distances. The slice-aware PF scheduler (mmwave-flex-tti-pf-mac-scheduler.cc, SetSlices/SetShares) enforces a hard
 * per-slice symbol share. Every `ctl` seconds the controller reads the MEASURED per-slice mean packet delay (FlowMonitor
 * deltas), optionally corrupted by a constant under-report `bias` on slice `biasSlice`, and either keeps the nominal
 * allocation (mode=none) or runs the decay-type CBF verifier (mode=cbf):
 *     floor_i = K_i / (eta*SLA_i + (1-eta)*x_i)         (allocation units, pool C), projection onto sum = C
 * with the delay model L_i(a) = K_i / a  (K_i calibrated from simulator runs, see --kA/--kB).
 * Output: one CSV row per control interval to `out`, summary line to stdout.
 */
#include "ns3/applications-module.h"
#include "ns3/config-store-module.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/internet-module.h"
#include "ns3/mmwave-flex-tti-pf-mac-scheduler.h"
#include "ns3/mmwave-helper.h"
#include "ns3/mmwave-point-to-point-epc-helper.h"
#include "ns3/mmwave-ue-net-device.h"
#include "ns3/lte-ue-rrc.h"
#include "ns3/mobility-module.h"
#include "ns3/point-to-point-helper.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <fstream>
#include <map>
#include <vector>

using namespace ns3;
using namespace mmwave;

static const double C_POOL = 60.0;
static const double M_BE = 1.0;


// measured allocation->delay table "a1:L1,a2:L2,..." (L decreasing in a); floor = g^{-1}(R) by log-linear interpolation
struct Table
{
    std::vector<double> a, L;
    bool empty() const { return a.empty(); }
    void Parse(const std::string& s)
    {
        std::stringstream ss(s);
        std::string tok;
        while (std::getline(ss, tok, ','))
        {
            size_t c = tok.find(':');
            if (c == std::string::npos) continue;
            a.push_back(std::stod(tok.substr(0, c)));
            L.push_back(std::stod(tok.substr(c + 1)));
        }
    }
    // smallest allocation whose delay is <= R. The target is clamped at the latency floor ell = 1.05 x the smallest tabulated delay
    // (Assumption 1 of the paper: f = g^{-1}(max{R, ell})), so the floor of a slice never exceeds the allocation that reaches ell.
    double Inv(double R) const
    {
        R = std::max(R, 1.05 * L.back());
        if (R >= L.front()) return a.front();
        if (R < L.back()) return a.back();
        for (size_t i = 0; i + 1 < a.size(); i++)
        {
            if (R <= L[i] && R >= L[i + 1])
            {
                double t = (std::log(L[i]) - std::log(R)) / (std::log(L[i]) - std::log(L[i + 1]));
                return a[i] + t * (a[i + 1] - a[i]);
            }
        }
        return a.back();
    }
};

struct Ctl
{
    std::string mode = "none";
    double eta = 0.3;
    double mBE = 1.0; // units reserved for best-effort (verifier floor for the BE slice)
    double ctl = 0.2;
    double warm = 3.0;
    double bias = 0.0;
    int biasSlice = 0;
    double slaA = 30, slaB = 60;
    double kA = 400, kB = 800; // ms*allocation-units: L_i = K_i / a_i (used if no table)
    Table tabA, tabB;
    std::vector<double> aNom = {30, 29, 1};
    std::vector<double> a = {30, 29, 1};
    std::map<Ipv4Address, int> sliceOfIp;
    Ptr<FlowMonitor> fm;
    Ptr<Ipv4FlowClassifier> cls;
    std::map<FlowId, std::pair<double, uint64_t>> last; // flow -> (delaySum s, rx)
    std::vector<double> lastL = {10, 10, 10};
    std::ofstream out;
    int nIntervals = 0;
    int violA = 0, violB = 0;
    double tau[2] = {1e9, 1e9};  // per-slice gate threshold [ms] on the moving-average residual (mode "gated")
    int gateT = 5;
    double capMargin = 1.0; // mode "cap" [ms]
    double mrDelta = 0.0; // mode "mrcbf": measurement-robust margin added to every report before the CBF [ms]
    double maxStep = 1e9; // mode "ratelim": max change of a slice allocation per control interval [units]
    std::string attack = "const";
    int qsrc = 0; // Little's-law queue source: 0 = source counts, 1 = gNB RLC buffer
    double rampT = 6.0;  // ramp duration [s]
    double margin = 0.9; // evasive attacker: report lhat - margin*tau     // moving-average length [control intervals]
    double lBase[2] = {0, 0};  // per-slice offset added to the Little's-law prediction [ms] (calibrated on clean runs)
    bool slicingOn = true;
} g;


static std::map<uint16_t, int> g_rntiSlice; // filled after attach
static double g_dSum[3] = {0, 0, 0};
static uint64_t g_dCnt[3] = {0, 0, 0};
static double g_bytes[3] = {0, 0, 0};
static uint64_t g_txCnt[3] = {0, 0, 0}; // packets sent by the sources (independent channel for the gated verifier)
static void
AppTx(int slice, Ptr<const Packet>)
{
    g_txCnt[slice]++;
}
static void
PdcpRx(uint16_t rnti, uint8_t lcid, uint32_t size, uint64_t delayNs)
{
    auto it = g_rntiSlice.find(rnti);
    if (it == g_rntiSlice.end() || lcid < 3)
    {
        return;
    }
    g_dSum[it->second] += delayNs * 1e-9;
    g_dCnt[it->second]++;
    g_bytes[it->second] += size;
}

static std::vector<double>
Project(const std::vector<double>& aNom, const std::vector<double>& l)
{
    double lo = -1e4, hi = 1e4;
    for (int it = 0; it < 80; it++)
    {
        double lam = (lo + hi) / 2, s = 0;
        for (size_t i = 0; i < aNom.size(); i++)
        {
            s += std::max(aNom[i] - lam, l[i]);
        }
        if (s > C_POOL)
        {
            lo = lam;
        }
        else
        {
            hi = lam;
        }
    }
    std::vector<double> r(aNom.size());
    for (size_t i = 0; i < aNom.size(); i++)
    {
        r[i] = std::max(aNom[i] - hi, l[i]);
    }
    return r;
}

static void
Control()
{
    std::vector<double> dsum(3, 0.0);
    std::vector<uint64_t> n(3, 0);
    static double pSum[3] = {0, 0, 0};
    static uint64_t pCnt[3] = {0, 0, 0};
    for (int k = 0; k < 3; k++)
    {
        dsum[k] = g_dSum[k] - pSum[k];
        n[k] = g_dCnt[k] - pCnt[k];
        pSum[k] = g_dSum[k];
        pCnt[k] = g_dCnt[k];
    }
    std::vector<double> L = g.lastL;
    for (int s = 0; s < 3; s++)
    {
        if (n[s] > 0)
        {
            L[s] = 1000.0 * dsum[s] / n[s];
        }
    }
    g.lastL = L;
    double t = Simulator::Now().GetSeconds();
    std::vector<double> x = L;
    // attack: "const" = constant under-report; "ramp" = linear from 0 at warm-up to bias after rampT s;
    // "evasive" = gate-aware attacker that knows the independent channel and reports lhat - margin*tau (applied below)
    double bNow = g.bias;
    if (g.attack == "ramp")
    {
        bNow = g.bias * std::min(1.0, std::max(0.0, (t - g.warm) / g.rampT));
    }
    if (bNow != 0.0 && g.attack != "evasive")
    {
        x[g.biasSlice] = std::max(x[g.biasSlice] - bNow, 0.0);
    }
    // independent channel: Little's law per slice, Lhat = queued packets / delivered rate (+ base); attacker does not control it
    static double qPrev[3] = {0, 0, 0};
    static std::vector<std::vector<double>> res(2);
    std::vector<double> lhat(3, 0.0);
    for (int k = 0; k < 3; k++)
    {
        double q, rate;
        if (g.qsrc == 1)
        { // queue = gNB RLC buffer bytes (scheduler BSR), rate = delivered PDCP bytes/s; unaffected by packet loss
            static double pBytes[3] = {0, 0, 0};
            q = MmWaveFlexTtiPfMacScheduler::GetSliceQueueBytes(k);
            rate = (g_bytes[k] - pBytes[k]) / g.ctl;
            pBytes[k] = g_bytes[k];
        }
        else
        { // queue = source packets sent - delivered (drifts if packets are lost)
            q = std::max(double(g_txCnt[k]) - double(g_dCnt[k]), 0.0);
            rate = n[k] / g.ctl;
        }
        lhat[k] = rate > 0 ? 1000.0 * 0.5 * (q + qPrev[k]) / rate + (k < 2 ? g.lBase[k] : 0.0) : g.lastL[k];
        qPrev[k] = q;
    }
    if (g.attack == "evasive" && t >= g.warm)
    {
        int j = g.biasSlice;
        x[j] = std::max(std::min(L[j], lhat[j] - g.margin * g.tau[j]), 0.0); // never over-report; residual stays at -margin*tau
    }
    std::vector<int> flag(2, 0);
    if (g.mode == "gated")
    {
        for (int i = 0; i < 2; i++)
        {
            res[i].push_back(x[i] - lhat[i]);
            if ((int)res[i].size() > g.gateT) res[i].erase(res[i].begin());
            double m = 0;
            for (double r : res[i]) m += r;
            m /= res[i].size();
            if ((int)res[i].size() == g.gateT && std::fabs(m) > g.tau[i])
            {
                x[i] = lhat[i];
                flag[i] = 1;
            }
        }
    }
    bool past = t >= g.warm;
    if (past)
    {
        g.nIntervals++;
        g.violA += (L[0] > g.slaA);
        g.violB += (L[1] > g.slaB);
    }
    g.out << t << "," << g.a[0] << "," << g.a[1] << "," << g.a[2] << "," << L[0] << "," << L[1] << "," << L[2]
          << "," << x[0] << "," << x[1] << "," << n[0] << "," << n[1] << "," << n[2] << "," << lhat[0] << "," << lhat[1] << "," << flag[0] << "," << flag[1] << "\n";
    if (g.mode == "cbf" || g.mode == "gated" || g.mode == "mrcbf" || g.mode == "ratelim" || g.mode == "cap")
    {
        std::vector<double> fl(3, g.mBE);
        double sla[2] = {g.slaA, g.slaB}, K[2] = {g.kA, g.kB};
        if (g.mode == "mrcbf")
        {
            sla[0] -= g.mrDelta; // measurement-robust CBF: barrier tightened by the assumed measurement-error bound
            sla[1] -= g.mrDelta;
        }
        for (int i = 0; i < 2; i++)
        {
            double R = std::max(g.eta * sla[i] + (1 - g.eta) * x[i], 1e-3);
            const Table& tb = (i == 0) ? g.tabA : g.tabB;
            fl[i] = tb.empty() ? K[i] / R : tb.Inv(R);
            if (g.mode == "cap") // floor never exceeds what the SLA (minus a margin) needs
            {
                double Rc = std::max(sla[i] - g.capMargin, 1e-3);
                fl[i] = std::min(fl[i], tb.empty() ? K[i] / Rc : tb.Inv(Rc));
            }
        }
        double sum = fl[0] + fl[1] + fl[2];
        if (sum > C_POOL)
        {
            for (auto& f : fl)
            {
                f *= C_POOL / sum;
            }
        }
        std::vector<double> aPrev = g.a;
        g.a = Project(g.aNom, fl);
        if (g.mode == "ratelim")
        {
            for (int i = 0; i < 2; i++)
                g.a[i] = std::min(std::max(g.a[i], aPrev[i] - g.maxStep), aPrev[i] + g.maxStep);
            g.a[2] = std::max(C_POOL - g.a[0] - g.a[1], g.mBE);
        }
    }
    else
    {
        g.a = g.aNom;
    }
    if (g.slicingOn)
    {
        MmWaveFlexTtiPfMacScheduler::SetShares({g.a[0] / C_POOL, g.a[1] / C_POOL, g.a[2] / C_POOL});
    }
    Simulator::Schedule(Seconds(g.ctl), &Control);
}

int
main(int argc, char* argv[])
{
    uint32_t nA = 3, nB = 3, nBE = 1;
    double simTime = 20.0, rateA = 2.0, rateB = 60.0, rateBE = 5.0; // Mbps per UE
    uint32_t pktA = 200, pktB = 1200;
    double dA = 40, dB = 60, dBE = 80; // distance (m)
    uint32_t seed = 1;
    std::string out = "slice_run.csv";
    bool slicing = true;
    int los = 0; // 0 = 3GPP random per seed, 1 = always LOS, 2 = never LOS
    bool traces = false;
    double bwMHz = 200.0;
    double onB = 0.05, offB = 0.05; // mean on/off [s] of slice-B on/off traffic
    double zUe = 1.5, zEnb = 3.0;
    std::string sched = "ns3::MmWaveFlexTtiPfMacScheduler";
    double aA = 30, aB = 29, aBE = 1;

    CommandLine cmd;
    cmd.AddValue("simTime", "s", simTime);
    cmd.AddValue("nA", "UEs in slice A", nA);
    cmd.AddValue("nB", "UEs in slice B", nB);
    cmd.AddValue("nBE", "UEs in best-effort slice", nBE);
    cmd.AddValue("rateA", "Mbps per slice-A UE (mean)", rateA);
    cmd.AddValue("rateB", "Mbps per slice-B UE (mean)", rateB);
    cmd.AddValue("rateBE", "Mbps best-effort UE", rateBE);
    cmd.AddValue("pktA", "bytes", pktA);
    cmd.AddValue("pktB", "bytes", pktB);
    cmd.AddValue("aA", "nominal alloc slice A (of 60)", aA);
    cmd.AddValue("aB", "nominal alloc slice B (of 60)", aB);
    cmd.AddValue("aBE", "nominal alloc BE (of 60)", aBE);
    cmd.AddValue("mode", "none|cbf", g.mode);
    cmd.AddValue("bias", "ms under-report on biasSlice", g.bias);
    cmd.AddValue("biasSlice", "0=A 1=B", g.biasSlice);
    cmd.AddValue("slaA", "ms", g.slaA);
    cmd.AddValue("slaB", "ms", g.slaB);
    cmd.AddValue("kA", "ms*units, L_A = kA/a_A", g.kA);
    cmd.AddValue("kB", "ms*units, L_B = kB/a_B", g.kB);
    std::string gAs, gBs;
    cmd.AddValue("gA", "measured table a:L,... for slice A", gAs);
    cmd.AddValue("gB", "measured table a:L,... for slice B", gBs);
    cmd.AddValue("mBE", "BE reserve (units of 60)", g.mBE);
    cmd.AddValue("eta", "CBF decay", g.eta);
    cmd.AddValue("tauA", "gate threshold slice A [ms] (mode=gated)", g.tau[0]);
    cmd.AddValue("tauB", "gate threshold slice B [ms] (mode=gated)", g.tau[1]);
    cmd.AddValue("qsrc", "predictor queue source: 0 counts, 1 RLC buffer", g.qsrc);
    cmd.AddValue("attack", "const|ramp|evasive", g.attack);
    cmd.AddValue("rampT", "ramp duration [s]", g.rampT);
    cmd.AddValue("margin", "evasive attacker margin (fraction of tau)", g.margin);
    cmd.AddValue("capMargin", "mode cap: margin below the SLA at which floors are capped [ms]", g.capMargin);
    cmd.AddValue("mrDelta", "mrcbf: SLA tightening = assumed measurement-error bound [ms]", g.mrDelta);
    cmd.AddValue("maxStep", "ratelim max allocation step per interval [units]", g.maxStep);
    cmd.AddValue("gateT", "gate moving-average length [intervals]", g.gateT);
    cmd.AddValue("lBaseA", "offset added to Little's-law prediction, slice A [ms]", g.lBase[0]);
    cmd.AddValue("lBaseB", "offset added to Little's-law prediction, slice B [ms]", g.lBase[1]);
    cmd.AddValue("ctl", "control interval [s]", g.ctl);
    cmd.AddValue("warm", "warm-up [s]", g.warm);
    cmd.AddValue("seed", "RNG run", seed);
    cmd.AddValue("sched", "scheduler TypeId", sched);
    cmd.AddValue("bw", "bandwidth MHz", bwMHz);
    cmd.AddValue("onB", "mean ON time slice B [s]", onB);
    cmd.AddValue("offB", "mean OFF time slice B [s]", offB);
    cmd.AddValue("traces", "enable mmwave traces", traces);
    cmd.AddValue("zUe", "UE height", zUe);
    cmd.AddValue("zEnb", "eNB height", zEnb);
    cmd.AddValue("slicing", "enable slice-aware scheduler", slicing);
    cmd.AddValue("los", "channel condition: 0 3GPP random, 1 always LOS, 2 never LOS", los);
    cmd.AddValue("out", "csv", out);
    cmd.Parse(argc, argv);
    RngSeedManager::SetSeed(12345);
    RngSeedManager::SetRun(seed);
    if (!gAs.empty()) g.tabA.Parse(gAs);
    if (!gBs.empty()) g.tabB.Parse(gBs);
    g.slicingOn = slicing;
    g.aNom = {aA, aB, aBE};
    g.a = g.aNom;

    Config::SetDefault("ns3::MmWavePhyMacCommon::Bandwidth", DoubleValue(bwMHz * 1e6));
    Config::SetDefault("ns3::MmWaveHelper::RlcAmEnabled", BooleanValue(false));
    Config::SetDefault("ns3::MmWaveHelper::HarqEnabled", BooleanValue(true));
    Config::SetDefault("ns3::MmWaveFlexTtiMacScheduler::HarqEnabled", BooleanValue(true));
    Config::SetDefault("ns3::LteRlcUmLowLat::ReportBufferStatusTimer", TimeValue(MicroSeconds(100.0)));
    Config::SetDefault("ns3::LteRlcUmLowLat::MaxTxBufferSize", UintegerValue(10 * 1024 * 1024));

    Ptr<MmWaveHelper> mmwaveHelper = CreateObject<MmWaveHelper>();
    mmwaveHelper->SetSchedulerType(sched);
    if (los == 1) mmwaveHelper->SetChannelConditionModelType("ns3::AlwaysLosChannelConditionModel");
    if (los == 2) mmwaveHelper->SetChannelConditionModelType("ns3::NeverLosChannelConditionModel");
    Ptr<MmWavePointToPointEpcHelper> epcHelper = CreateObject<MmWavePointToPointEpcHelper>();
    mmwaveHelper->SetEpcHelper(epcHelper);
    mmwaveHelper->SetHarqEnabled(true);

    Ptr<Node> pgw = epcHelper->GetPgwNode();
    NodeContainer remoteHostContainer;
    remoteHostContainer.Create(1);
    Ptr<Node> remoteHost = remoteHostContainer.Get(0);
    InternetStackHelper internet;
    internet.Install(remoteHostContainer);
    PointToPointHelper p2ph;
    p2ph.SetDeviceAttribute("DataRate", DataRateValue(DataRate("100Gb/s")));
    p2ph.SetDeviceAttribute("Mtu", UintegerValue(1500));
    p2ph.SetChannelAttribute("Delay", TimeValue(MicroSeconds(100)));
    NetDeviceContainer internetDevices = p2ph.Install(pgw, remoteHost);
    Ipv4AddressHelper ipv4h;
    ipv4h.SetBase("1.0.0.0", "255.0.0.0");
    ipv4h.Assign(internetDevices);
    Ipv4StaticRoutingHelper rh;
    Ptr<Ipv4StaticRouting> rhRoute = rh.GetStaticRouting(remoteHost->GetObject<Ipv4>());
    rhRoute->AddNetworkRouteTo(Ipv4Address("7.0.0.0"), Ipv4Mask("255.0.0.0"), 1);

    NodeContainer ueNodes, enbNodes;
    enbNodes.Create(1);
    uint32_t nUe = nA + nB + nBE;
    ueNodes.Create(nUe);
    std::vector<int> sliceOfUe;
    for (uint32_t i = 0; i < nA; i++) sliceOfUe.push_back(0);
    for (uint32_t i = 0; i < nB; i++) sliceOfUe.push_back(1);
    for (uint32_t i = 0; i < nBE; i++) sliceOfUe.push_back(2);

    Ptr<ListPositionAllocator> enbPos = CreateObject<ListPositionAllocator>();
    enbPos->Add(Vector(0, 0, zEnb));
    MobilityHelper enbMob;
    enbMob.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    enbMob.SetPositionAllocator(enbPos);
    enbMob.Install(enbNodes);
    Ptr<ListPositionAllocator> uePos = CreateObject<ListPositionAllocator>();
    for (uint32_t i = 0; i < nUe; i++)
    {
        double d = sliceOfUe[i] == 0 ? dA : (sliceOfUe[i] == 1 ? dB : dBE);
        uePos->Add(Vector(d + 2.0 * i, 0, zUe));
    }
    MobilityHelper ueMob;
    ueMob.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    ueMob.SetPositionAllocator(uePos);
    ueMob.Install(ueNodes);

    NetDeviceContainer enbDevs = mmwaveHelper->InstallEnbDevice(enbNodes);
    NetDeviceContainer ueDevs = mmwaveHelper->InstallUeDevice(ueNodes);
    internet.Install(ueNodes);
    Ipv4InterfaceContainer ueIp = epcHelper->AssignUeIpv4Address(NetDeviceContainer(ueDevs));
    for (uint32_t u = 0; u < nUe; u++)
    {
        Ptr<Ipv4StaticRouting> r = rh.GetStaticRouting(ueNodes.Get(u)->GetObject<Ipv4>());
        r->SetDefaultRoute(epcHelper->GetUeDefaultGatewayAddress(), 1);
        g.sliceOfIp[ueIp.GetAddress(u)] = sliceOfUe[u];
    }
    mmwaveHelper->AttachToClosestEnb(ueDevs, enbDevs);

    // downlink traffic: exponential on/off, mean rate per UE
    uint16_t port = 1234;
    ApplicationContainer apps;
    ApplicationContainer sinks;
    Ptr<UniformRandomVariable> jit = CreateObject<UniformRandomVariable>();
    for (uint32_t u = 0; u < nUe; u++)
    {
        PacketSinkHelper sink("ns3::UdpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), port));
        ApplicationContainer sk = sink.Install(ueNodes.Get(u));
        sinks.Add(sk);
        apps.Add(sk);
        int s = sliceOfUe[u];
        double mean = s == 0 ? rateA : (s == 1 ? rateB : rateBE);
        uint32_t pkt = s == 0 ? pktA : (s == 1 ? pktB : 1000);
        double onT = (s == 1) ? onB : 0.05, offT = (s == 1) ? offB : 0.05;
        double duty = onT / (onT + offT); // peak rate = mean/duty
        OnOffHelper on("ns3::UdpSocketFactory", InetSocketAddress(ueIp.GetAddress(u), port));
        on.SetAttribute("PacketSize", UintegerValue(pkt));
        on.SetAttribute("DataRate", DataRateValue(DataRate(static_cast<uint64_t>(mean / duty * 1e6))));
        on.SetAttribute("OnTime", StringValue("ns3::ExponentialRandomVariable[Mean=" + std::to_string(onT) + "]"));
        on.SetAttribute("OffTime", StringValue("ns3::ExponentialRandomVariable[Mean=" + std::to_string(offT) + "]"));
        ApplicationContainer a = on.Install(remoteHost);
        a.Start(Seconds(1.5 + 0.001 * u + jit->GetValue(0, 0.01)));
        a.Get(0)->TraceConnectWithoutContext("Tx", MakeBoundCallback(&AppTx, s));
        apps.Add(a);
    }
    apps.Stop(Seconds(simTime));

    // slice map by RNTI: RNTIs exist only after RRC connection, so install the map after attach
    std::vector<Ptr<NetDevice>> ueDevVec;
    for (uint32_t u = 0; u < nUe; u++) ueDevVec.push_back(ueDevs.Get(u));
    // wait until every UE is RRC-connected (RNTIs and bearers exist), then install the slice map and the PDCP trace
    struct Setup
    {
        std::vector<Ptr<NetDevice>> devs;
        std::vector<int> sliceOfUe;
        bool slicing;
        void Poll()
        {
            bool all = true;
            for (auto& d : devs)
            {
                Ptr<MmWaveUeNetDevice> u = DynamicCast<MmWaveUeNetDevice>(d);
                if (u->GetRrc()->GetState() != LteUeRrc::CONNECTED_NORMALLY)
                {
                    all = false;
                }
                ObjectMapValue drbs;
                u->GetRrc()->GetAttribute("DataRadioBearerMap", drbs);
                if (drbs.GetN() == 0)
                {
                    all = false; // data radio bearer not set up yet: a PDCP trace connected now would miss it
                }
            }
            if (!all)
            {
                Simulator::Schedule(Seconds(0.05), &Setup::Poll, this);
                return;
            }
            std::map<uint16_t, int> rntiToSlice;
            for (size_t u = 0; u < devs.size(); u++)
            {
                uint16_t r = DynamicCast<MmWaveUeNetDevice>(devs[u])->GetRrc()->GetRnti();
                rntiToSlice[r] = sliceOfUe[u];
                g_rntiSlice[r] = sliceOfUe[u];
                std::cout << "RNTI " << r << " -> slice " << sliceOfUe[u] << " (connected, DRB up at " << Simulator::Now().GetSeconds() << " s)" << std::endl;
            }
            if (slicing)
            {
                MmWaveFlexTtiPfMacScheduler::SetSlices(rntiToSlice, {g.a[0] / C_POOL, g.a[1] / C_POOL, g.a[2] / C_POOL});
            }
            Config::ConnectWithoutContext("/NodeList/*/DeviceList/*/$ns3::MmWaveUeNetDevice/LteUeRrc/DataRadioBearerMap/*/LtePdcp/RxPDU",
                                          MakeCallback(&PdcpRx));
        }
    };
    Setup* setup = new Setup{std::vector<Ptr<NetDevice>>(), sliceOfUe, slicing};
    for (uint32_t u = 0; u < nUe; u++) setup->devs.push_back(ueDevs.Get(u));
    Simulator::Schedule(Seconds(0.05), &Setup::Poll, setup);

    if (traces) { mmwaveHelper->EnableTraces(); }
    FlowMonitorHelper fmh;
    g.fm = fmh.InstallAll();
    g.cls = DynamicCast<Ipv4FlowClassifier>(fmh.GetClassifier());
    g.out.open(out);
    g.out << "t,aA,aB,aBE,LA,LB,LBE,xA,xB,nA,nB,nBE,lhA,lhB,flagA,flagB\n";
    Simulator::Schedule(Seconds(1.6), &Control);
    Simulator::Stop(Seconds(simTime));
    Simulator::Run();
    g.out.close();
    g.fm->CheckForLostPackets();
    for (auto& kv : g.fm->GetFlowStats())
    {
        Ipv4FlowClassifier::FiveTuple t = g.cls->FindFlow(kv.first);
        std::cout << "FLOW " << t.sourceAddress << "->" << t.destinationAddress << " tx=" << kv.second.txPackets
                  << " rx=" << kv.second.rxPackets << " lost=" << kv.second.lostPackets << " meanDelay_ms="
                  << (kv.second.rxPackets ? 1000.0 * kv.second.delaySum.GetSeconds() / kv.second.rxPackets : -1) << std::endl;
    }
    Simulator::Destroy();
    double tspan = simTime - 1.5;
    {
        double sb[3] = {0, 0, 0};
        for (uint32_t u = 0; u < nUe; u++)
        {
            sb[sliceOfUe[u]] += DynamicCast<PacketSink>(sinks.Get(u))->GetTotalRx();
        }
        std::cout << "SINK_Mbps A=" << sb[0] * 8 / tspan / 1e6 << " B=" << sb[1] * 8 / tspan / 1e6 << " BE=" << sb[2] * 8 / tspan / 1e6 << std::endl;
    }
    std::cout << "THROUGHPUT_Mbps A=" << g_bytes[0] * 8 / tspan / 1e6 << " B=" << g_bytes[1] * 8 / tspan / 1e6 << " BE=" << g_bytes[2] * 8 / tspan / 1e6 << std::endl;
    std::cout << "SUMMARY mode=" << g.mode << " bias=" << g.bias << " slice=" << g.biasSlice << " intervals=" << g.nIntervals
              << " violA=" << (g.nIntervals ? double(g.violA) / g.nIntervals : 0) << " violB="
              << (g.nIntervals ? double(g.violB) / g.nIntervals : 0) << std::endl;
    return 0;
}
