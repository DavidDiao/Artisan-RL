using Artisan.CraftingLogic.CraftData;
using Artisan.RawInformation.Character;
using ECommons.DalamudServices;
using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Reflection;

namespace Artisan.CraftingLogic.Solvers.RL;

/// <summary>
/// Pure C# zero-dependency SIMD neural network inference and feature extraction engine (no Python / Torch native DLLs).
/// Bit-aligned with SynthZero v13's 124-dim Markovian global features + 38x28 exact integer lookahead features,
/// with an integrated Critic-free full-terminal paired CRN Monte Carlo lookahead engine built on Artisan's simulator.
/// </summary>
internal sealed class RLModelInference
{
    public const int NumActions = 38;
    public const int GlobalFeatDim = 124;
    public const int NumConditions = 11;
    public const int ActionFeatDim = 28;
    private const uint ExpectedMagic = 0x33574C52; // "RLW3" little-endian

    public static readonly Skills[] ActionOrder =
    [
        // [0..7] Progress synthesis actions
        Skills.BasicSynthesis,
        Skills.CarefulSynthesis,
        Skills.PrudentSynthesis,
        Skills.RapidSynthesis,
        Skills.Groundwork,
        Skills.MuscleMemory,
        Skills.IntensiveSynthesis,
        Skills.DelicateSynthesis,
        // [8..20] Quality touch actions
        Skills.BasicTouch,
        Skills.StandardTouch,
        Skills.AdvancedTouch,
        Skills.PrudentTouch,
        Skills.PreparatoryTouch,
        Skills.PreciseTouch,
        Skills.Reflect,
        Skills.ByregotsBlessing,
        Skills.HastyTouch,
        Skills.DaringTouch,
        Skills.TrainedFinesse,
        Skills.RefinedTouch,
        Skills.TrainedEye,
        // [21..26] Durability restoration & reduction actions
        Skills.MastersMend,
        Skills.ImmaculateMend,
        Skills.Manipulation,
        Skills.WasteNot,
        Skills.WasteNot2,
        Skills.TrainedPerfection,
        // [27..32] Buff & utility actions
        Skills.Veneration,
        Skills.Innovation,
        Skills.GreatStrides,
        Skills.FinalAppraisal,
        Skills.Observe,
        Skills.TricksOfTrade,
        // [33..35] Specialist-only actions
        Skills.HeartAndSoul,
        Skills.QuickInnovation,
        Skills.CarefulObservation,
        // [36] Early abandon on doomed states
        Skills.AbandonCraft,
        // [37] Cosmic Exploration duty action: Stellar Steady Hand (100% success rate for next 3 steps)
        Skills.SteadyHand,
    ];

    private static readonly int[] ActionWaitSec =
    [
        3, 3, 3, 3, 3, 3, 3, 3,
        3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
        3, 3, 2, 2, 2, 3,
        2, 2, 2, 2, 3, 3,
        3, 3, 3,
        1, 2,
    ];

    private static readonly double[] ActionRealSec =
    [
        2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50,
        2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50,
        2.50, 2.50, 1.25, 1.25, 1.25, 2.50,
        1.25, 1.25, 1.25, 1.25, 2.50, 2.50,
        2.50, 2.50, 1.25,
        1.00, 1.25,
    ];

    private static readonly bool[] ActionSkipsBuffTicks =
    [
        false, false, false, false, false, false, false, false,
        false, false, false, false, false, false, false, false, false, false, false, false, false,
        false, false, false, false, false, false,
        false, false, false, true,  false, false,
        true,  true,  true,
        true,  false,
    ];

    private static readonly bool[] ActionRerollsCondition =
    [
        true,  true,  true,  true,  true,  true,  true,  true,
        true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,
        true,  true,  true,  true,  true,  true,
        true,  true,  true,  false, true,  true,
        false, false, true,
        false, true,
    ];

    private sealed class LinearLayer
    {
        public readonly int OutDim;
        public readonly int InDim;
        public readonly float[] Weight; // [OutDim * InDim]
        public readonly float[] Bias;   // [OutDim]

        public LinearLayer(BinaryReader br)
        {
            OutDim = br.ReadInt32();
            InDim = br.ReadInt32();
            Weight = ReadFloatArray(br, OutDim * InDim);
            Bias = ReadFloatArray(br, OutDim);
        }

        public void Forward(ReadOnlySpan<float> x, Span<float> y)
        {
            int simdWidth = Vector<float>.Count;
            for (int r = 0; r < OutDim; ++r)
            {
                int rowOffset = r * InDim;
                float sum = Bias[r];
                int c = 0;
                if (Vector.IsHardwareAccelerated && InDim >= simdWidth)
                {
                    var acc = Vector<float>.Zero;
                    int limit = InDim - simdWidth;
                    for (; c <= limit; c += simdWidth)
                    {
                        var vw = new Vector<float>(Weight.AsSpan(rowOffset + c, simdWidth));
                        var vx = new Vector<float>(x.Slice(c, simdWidth));
                        acc += vw * vx;
                    }
                    for (int k = 0; k < simdWidth; ++k)
                        sum += acc[k];
                }
                for (; c < InDim; ++c)
                    sum += Weight[rowOffset + c] * x[c];
                y[r] = sum;
            }
        }
    }

    private sealed class LayerNorm1D
    {
        public readonly int Dim;
        public readonly float[] Gamma;
        public readonly float[] Beta;

        public LayerNorm1D(BinaryReader br)
        {
            Dim = br.ReadInt32();
            Gamma = ReadFloatArray(br, Dim);
            Beta = ReadFloatArray(br, Dim);
        }

        public void ForwardInPlace(Span<float> x)
        {
            float mean = 0f;
            for (int i = 0; i < Dim; ++i)
                mean += x[i];
            mean /= Dim;

            float varSum = 0f;
            for (int i = 0; i < Dim; ++i)
            {
                float d = x[i] - mean;
                varSum += d * d;
            }
            float invStd = 1.0f / MathF.Sqrt(varSum / Dim + 1e-5f);
            for (int i = 0; i < Dim; ++i)
                x[i] = (x[i] - mean) * invStd * Gamma[i] + Beta[i];
        }
    }

    private sealed class FiLMBlock
    {
        public readonly LinearLayer Fc1;
        public readonly LayerNorm1D Ln1;
        public readonly LinearLayer Fc2;
        public readonly LayerNorm1D Ln2;
        public readonly LinearLayer Film;

        public FiLMBlock(BinaryReader br)
        {
            Fc1 = new LinearLayer(br);
            Ln1 = new LayerNorm1D(br);
            Fc2 = new LinearLayer(br);
            Ln2 = new LayerNorm1D(br);
            Film = new LinearLayer(br);
        }

        public void ForwardInPlace(Span<float> z, ReadOnlySpan<float> regimeCtx)
        {
            int d = z.Length;
            Span<float> h1 = stackalloc float[d];
            Span<float> h2 = stackalloc float[d];
            Span<float> gb = stackalloc float[d * 2];

            Fc1.Forward(z, h1);
            Ln1.ForwardInPlace(h1);
            SiLUInPlace(h1);

            Fc2.Forward(h1, h2);
            Ln2.ForwardInPlace(h2);

            Film.Forward(regimeCtx, gb);
            for (int i = 0; i < d; ++i)
            {
                float mod = (1.0f + gb[i]) * h2[i] + gb[d + i];
                z[i] = SiLU(z[i] + mod);
            }
        }
    }

    private sealed class SpecializedHead
    {
        public readonly LinearLayer PolicyIdHead;
        public readonly LinearLayer GlobalToAct;
        public readonly LinearLayer ScorerFc1;
        public readonly LinearLayer ScorerFc2;
        public readonly LinearLayer ValueFc1;
        public readonly LinearLayer ValueFc2;

        public SpecializedHead(BinaryReader br)
        {
            PolicyIdHead = new LinearLayer(br);
            GlobalToAct = new LinearLayer(br);
            ScorerFc1 = new LinearLayer(br);
            ScorerFc2 = new LinearLayer(br);
            ValueFc1 = new LinearLayer(br);
            ValueFc2 = new LinearLayer(br);
        }

        public float Forward(
            ReadOnlySpan<float> z,
            ReadOnlySpan<float> hActAll,
            ReadOnlySpan<float> actFeatsAll,
            int actEmbDim,
            Span<float> outLogits)
        {
            PolicyIdHead.Forward(z, outLogits);

            int gCtxDim = GlobalToAct.OutDim;
            Span<float> gCtx = stackalloc float[gCtxDim];
            GlobalToAct.Forward(z, gCtx);

            int relInDim = gCtxDim + actEmbDim + ActionFeatDim;
            Span<float> relIn = stackalloc float[relInDim];
            gCtx.CopyTo(relIn.Slice(0, gCtxDim));

            Span<float> sHid = stackalloc float[ScorerFc1.OutDim];
            Span<float> sOut = stackalloc float[1];

            for (int a = 0; a < NumActions; ++a)
            {
                hActAll.Slice(a * actEmbDim, actEmbDim).CopyTo(relIn.Slice(gCtxDim, actEmbDim));
                actFeatsAll.Slice(a * ActionFeatDim, ActionFeatDim).CopyTo(relIn.Slice(gCtxDim + actEmbDim, ActionFeatDim));

                ScorerFc1.Forward(relIn, sHid);
                SiLUInPlace(sHid);
                ScorerFc2.Forward(sHid, sOut);
                outLogits[a] += sOut[0];
            }

            Span<float> vHid = stackalloc float[ValueFc1.OutDim];
            Span<float> vOut = stackalloc float[1];
            ValueFc1.Forward(z, vHid);
            SiLUInPlace(vHid);
            ValueFc2.Forward(vHid, vOut);
            return vOut[0];
        }
    }

    public static readonly RLModelInference Instance = new();

    public bool IsLoaded { get; private set; }
    public string Summary { get; private set; } = "";
    public string LoadError { get; private set; } = "Not initialized";

    private int _globalDim;
    private int _actDim;
    private int _hiddenDim;
    private int _actEmbDim;
    private int _regimeCtxDim;
    private LinearLayer _actFc = null!;
    private LayerNorm1D _actLn = null!;
    private LinearLayer _regNetFc1 = null!;
    private LayerNorm1D _regNetLn1 = null!;
    private LinearLayer _regNetFc2 = null!;
    private LinearLayer _globalInFc = null!;
    private LayerNorm1D _globalInLn = null!;
    private FiLMBlock[] _blocks = [];
    private SpecializedHead _regHead = null!;
    private SpecializedHead _expHead = null!;

    private RLModelInference()
    {
        TryLoadDefault();
    }

    public void TryLoadDefault()
    {
        try
        {
            string? dir = Svc.PluginInterface?.AssemblyLocation?.DirectoryName;
            if (!string.IsNullOrEmpty(dir))
            {
                foreach (var rel in new[] { "rl_policy_v3.bin", Path.Combine("Assets", "rl_policy_v3.bin") })
                {
                    string candidate = Path.Combine(dir, rel);
                    if (File.Exists(candidate))
                    {
                        using var fs = File.OpenRead(candidate);
                        LoadFromStream(fs);
                        return;
                    }
                }
            }

            var asm = Assembly.GetExecutingAssembly();
            foreach (var resName in asm.GetManifestResourceNames())
            {
                if (resName.EndsWith("rl_policy_v3.bin", StringComparison.OrdinalIgnoreCase))
                {
                    using var rs = asm.GetManifestResourceStream(resName);
                    if (rs != null)
                    {
                        LoadFromStream(rs);
                        return;
                    }
                }
            }

            LoadError = "rl_policy_v3.bin weight file not found";
        }
        catch (Exception ex)
        {
            IsLoaded = false;
            LoadError = ex.Message;
        }
    }

    public void LoadFromStream(Stream stream)
    {
        using var br = new BinaryReader(stream);
        uint magic = br.ReadUInt32();
        if (magic != ExpectedMagic)
            throw new InvalidDataException($"RL weight file magic mismatch: 0x{magic:X8}");

        _globalDim = br.ReadInt32();
        _actDim = br.ReadInt32();
        int numActs = br.ReadInt32();
        _hiddenDim = br.ReadInt32();
        int numBlocks = br.ReadInt32();
        _actEmbDim = br.ReadInt32();
        _regimeCtxDim = br.ReadInt32();

        if (_actDim != ActionFeatDim || numActs != NumActions)
            throw new InvalidDataException($"Action feature dimension mismatch ({_actDim}/{numActs})");

        _actFc = new LinearLayer(br);
        _actLn = new LayerNorm1D(br);
        _regNetFc1 = new LinearLayer(br);
        _regNetLn1 = new LayerNorm1D(br);
        _regNetFc2 = new LinearLayer(br);
        _globalInFc = new LinearLayer(br);
        _globalInLn = new LayerNorm1D(br);

        _blocks = new FiLMBlock[numBlocks];
        for (int b = 0; b < numBlocks; ++b)
            _blocks[b] = new FiLMBlock(br);

        _regHead = new SpecializedHead(br);
        _expHead = new SpecializedHead(br);

        IsLoaded = true;
        LoadError = "";
        Summary = $"SynthZero v13 FiLM-{_hiddenDim}x{numBlocks} DualHead (G={_globalDim}/A={_actDim}, SIMD={(Vector.IsHardwareAccelerated ? "ON" : "OFF")})";
    }

    public (Skills BestSkill, float BestProb, float Value, bool UsedMc, float? McScore) SelectAction(
        CraftState craft,
        StepState step,
        RLSceneContext ctx,
        double elapsedRealSec,
        int rawActionsUsed)
    {
        Span<float> gFeats = stackalloc float[GlobalFeatDim];
        Span<float> aFeats = stackalloc float[NumActions * ActionFeatDim];
        Span<byte> mask = stackalloc byte[NumActions];

        var featCtx = _actDim >= 15 ? (ctx with { UseSafetyShield = false }) : ctx;
        ExtractFeatures(craft, step, featCtx, gFeats, aFeats, mask);

        Span<float> logits = stackalloc float[NumActions];
        float val = ForwardSingle(gFeats, aFeats, mask, logits);

        // Post-hoc deterministic safe-completion shield filtering: preserves action-feature pooling distribution matching unmasked training
        if (ctx.UseSafetyShield && _actDim >= 15)
        {
            bool anySafePost = false;
            for (int a = 0; a < NumActions; ++a)
            {
                if (mask[a] != 0 && aFeats[a * ActionFeatDim + 14] > 0.5f)
                {
                    anySafePost = true;
                    break;
                }
            }
            if (anySafePost)
            {
                for (int a = 0; a < NumActions; ++a)
                {
                    if (mask[a] != 0 && aFeats[a * ActionFeatDim + 14] < 0.5f)
                    {
                        mask[a] = 0;
                        logits[a] = -1e9f;
                    }
                }
            }
        }

        Span<float> probs = stackalloc float[NumActions];
        SoftmaxMasked(logits, mask, probs, out int bestIdx, out float bestProb, out int validCount);
        if (validCount == 0)
            return (Skills.BasicSynthesis, 0f, val, false, null);

        // Adaptive Critic-free full-terminal paired CRN Monte Carlo lookahead (aligned with SynthZero v13 C++ engine)
        const int idxAbandon = 36;
        const int idxSteady = 37;
        int tgtQ = ctx.IsCollectableMode ? ctx.TierQ3 : craft.CraftQualityMax;
        var simCraft = craft.CraftConditionProbabilities.Length > 0
            ? craft
            : craft with { CraftConditionProbabilities = craft.ConditionOdds };
        bool curGuar = RLSafeShield.HasGuaranteedCompletion(simCraft, step);

        bool isStep1Binary = (step.Index == 1 && step.PrevComboAction == Skills.None && validCount == 2
            && (!craft.CraftExpert || bestProb < 0.78f));
        bool canAbandon = (NumActions > idxAbandon && mask[idxAbandon] != 0 && step.Index >= 8
            && (bestIdx == idxAbandon || (!craft.CraftExpert && !curGuar)));
        bool hasSteadyCand = (step.SteadyHandCharges > 0 && step.SteadyHandLeft == 0 && NumActions > idxSteady && mask[idxSteady] != 0
            && (probs[idxSteady] >= 0.03f || (step.Condition != Condition.Good && step.Condition != Condition.Excellent && step.Condition != Condition.Pliant)));
        bool checkDoomed = (canAbandon && val < 1.0f);
        bool isTacticalGood = (step.Condition == Condition.Good && step.Quality < tgtQ && (!craft.CraftExpert || bestProb < 0.88f));
        bool isTpFork = (step.TrainedPerfectionActive && (step.Quality < tgtQ || step.Progress < craft.CraftProgress));
        bool isEndgameCliff = (!craft.CraftExpert && step.IQStacks >= 6 && step.Quality < tgtQ && bestProb < 0.94f);
        bool isSpeedKill = (!craft.CraftExpert && step.IQStacks >= 4 && step.Quality >= (tgtQ * 11) / 20 && step.Quality < tgtQ && bestProb < 0.96f);

        int effMcRollouts = (hasSteadyCand || step.SteadyHandLeft > 0) ? Math.Max(ctx.McRollouts, 12) : ctx.McRollouts;
        if (effMcRollouts > 0 && validCount > 1 && (isStep1Binary || checkDoomed || hasSteadyCand || step.SteadyHandLeft > 0
            || isTacticalGood || isTpFork || isEndgameCliff || isSpeedKill || bestProb < 0.78f))
        {
            Span<int> topIdx = stackalloc int[5];
            int candCount;
            if (isStep1Binary)
            {
                candCount = 0;
                topIdx[candCount++] = bestIdx;
                for (int a = 0; a < NumActions && candCount < 2; ++a)
                {
                    if (mask[a] != 0 && a != bestIdx) topIdx[candCount++] = a;
                }
            }
            else
            {
                candCount = PickTopCandidates(probs, mask, bestIdx, bestProb, topIdx);
                static void EnsureCand(Span<int> buf, ref int cnt, ReadOnlySpan<byte> m, int a)
                {
                    if (cnt >= buf.Length || a < 0 || a >= NumActions || m[a] == 0) return;
                    for (int i = 0; i < cnt; ++i) if (buf[i] == a) return;
                    buf[cnt++] = a;
                }

                if (hasSteadyCand) EnsureCand(topIdx, ref candCount, mask, idxSteady);
                if (step.SteadyHandLeft > 0)
                {
                    EnsureCand(topIdx, ref candCount, mask, 3);  // RapidSynthesis
                    EnsureCand(topIdx, ref candCount, mask, 17); // DaringTouch
                    EnsureCand(topIdx, ref candCount, mask, 16); // HastyTouch
                }
                if (isTpFork)
                {
                    if (step.Quality < tgtQ) EnsureCand(topIdx, ref candCount, mask, 12); // PreparatoryTouch
                    if (step.Progress < craft.CraftProgress) EnsureCand(topIdx, ref candCount, mask, 4); // Groundwork
                }
                if (isTacticalGood && (!craft.CraftExpert || probs[32] >= 0.02f || probs[13] >= 0.02f))
                {
                    EnsureCand(topIdx, ref candCount, mask, 32); // TricksOfTrade
                    EnsureCand(topIdx, ref candCount, mask, 13); // PreciseTouch
                    if (step.IQStacks >= 7 && step.Quality < tgtQ) EnsureCand(topIdx, ref candCount, mask, 15); // ByregotsBlessing
                }
                if (isEndgameCliff || isSpeedKill)
                {
                    if (isSpeedKill || probs[15] >= 0.02f) EnsureCand(topIdx, ref candCount, mask, 15); // ByregotsBlessing
                    if (step.GreatStridesLeft == 0 || probs[29] >= 0.02f) EnsureCand(topIdx, ref candCount, mask, 29); // GreatStrides
                    if (isEndgameCliff && step.InnovationLeft == 0) EnsureCand(topIdx, ref candCount, mask, 28); // Innovation
                }
            }

            if (candCount > 1 || checkDoomed)
            {
                int mStreams = craft.CraftExpert ? Math.Min(32, Math.Max(16, effMcRollouts * 2)) : effMcRollouts;
                int chosenIdx = RunMonteCarloLookahead(
                    simCraft, step, ctx, elapsedRealSec, isStep1Binary,
                    topIdx.Slice(0, candCount), probs, mStreams, out float winScore, out float winRawMean, out float winRawSe);
                float abandonScore = (float)(-0.05 * (elapsedRealSec + 1.0));
                if (canAbandon && winRawMean + winRawSe < abandonScore - 0.15f)
                    return (Skills.AbandonCraft, 1.0f, val, true, abandonScore);
                return (ActionOrder[chosenIdx], probs[chosenIdx], val, true, winScore);
            }
        }

        return (ActionOrder[bestIdx], bestProb, val, false, null);
    }

    public float ForwardSingle(
        ReadOnlySpan<float> globalFeats102,
        ReadOnlySpan<float> actionFeats,
        ReadOnlySpan<byte> mask,
        Span<float> outLogits)
    {
        var g = globalFeats102.Slice(0, _globalDim);

        Span<float> hAct = stackalloc float[NumActions * _actEmbDim];
        Span<float> actMean = stackalloc float[_actEmbDim];
        Span<float> actMax = stackalloc float[_actEmbDim];
        for (int k = 0; k < _actEmbDim; ++k)
        {
            actMean[k] = 0f;
            actMax[k] = -1e4f;
        }

        int validCnt = 0;
        for (int a = 0; a < NumActions; ++a)
        {
            var dst = hAct.Slice(a * _actEmbDim, _actEmbDim);
            _actFc.Forward(actionFeats.Slice(a * ActionFeatDim, ActionFeatDim), dst);
            _actLn.ForwardInPlace(dst);
            SiLUInPlace(dst);

            if (mask[a] != 0)
            {
                ++validCnt;
                for (int k = 0; k < _actEmbDim; ++k)
                {
                    actMean[k] += dst[k];
                    if (dst[k] > actMax[k])
                        actMax[k] = dst[k];
                }
            }
        }

        if (validCnt > 0)
        {
            float inv = 1.0f / validCnt;
            for (int k = 0; k < _actEmbDim; ++k)
                actMean[k] *= inv;
        }
        else
        {
            actMax.Clear();
        }

        // Extract Regime conditioning vector: g[54:59] (5) + g[62:64] (2) + g[75:88] (13) + g[94:_globalDim]
        int extraReg = Math.Max(0, _globalDim - 94);
        int rawRegDim = 20 + extraReg;
        Span<float> rawReg = stackalloc float[rawRegDim];
        g.Slice(54, 5).CopyTo(rawReg.Slice(0, 5));
        g.Slice(62, 2).CopyTo(rawReg.Slice(5, 2));
        g.Slice(75, 13).CopyTo(rawReg.Slice(7, 13));
        if (extraReg > 0)
            g.Slice(94, extraReg).CopyTo(rawReg.Slice(20, extraReg));

        Span<float> regHid = stackalloc float[_regimeCtxDim];
        Span<float> regCtx = stackalloc float[_regimeCtxDim];
        _regNetFc1.Forward(rawReg, regHid);
        _regNetLn1.ForwardInPlace(regHid);
        SiLUInPlace(regHid);
        _regNetFc2.Forward(regHid, regCtx);
        SiLUInPlace(regCtx);

        int inDim = _globalDim + _actEmbDim * 2;
        Span<float> gIn = stackalloc float[inDim];
        g.CopyTo(gIn.Slice(0, _globalDim));
        actMean.CopyTo(gIn.Slice(_globalDim, _actEmbDim));
        actMax.CopyTo(gIn.Slice(_globalDim + _actEmbDim, _actEmbDim));

        Span<float> z = stackalloc float[_hiddenDim];
        _globalInFc.Forward(gIn, z);
        _globalInLn.ForwardInPlace(z);
        SiLUInPlace(z);

        for (int b = 0; b < _blocks.Length; ++b)
            _blocks[b].ForwardInPlace(z, regCtx);

        bool isExpert = g[62] > 0.5f;
        var head = isExpert ? _expHead : _regHead;
        float val = head.Forward(z, hAct, actionFeats, _actEmbDim, outLogits);

        for (int a = 0; a < NumActions; ++a)
        {
            if (mask[a] == 0)
                outLogits[a] = -1e9f;
        }
        return val;
    }

    public static void ExtractFeatures(
        CraftState craft,
        StepState s,
        RLSceneContext ctx,
        Span<float> gOut,
        Span<float> aOut,
        Span<byte> mOut)
    {
        gOut.Clear();
        aOut.Clear();
        ComputeValidMask(craft, s, ctx, mOut);

        int maxP = Math.Max(1, craft.CraftProgress);
        int tgtQ = ctx.IsCollectableMode ? Math.Max(1, ctx.TierQ3) : Math.Max(1, craft.CraftQualityMax);
        int maxD = Math.Max(1, craft.CraftDurability);
        int maxC = Math.Max(1, craft.StatCP);
        int bp = Math.Max(1, ExactBaseProgress(craft));
        int bq = Math.Max(1, ExactBaseQuality(craft));

        int remP = Math.Max(0, craft.CraftProgress - s.Progress);
        int remQ = Math.Max(0, tgtQ - s.Quality);
        int nextTierQ = ctx.IsCollectableMode
            ? (s.Quality < ctx.TierQ1 ? ctx.TierQ1 : (s.Quality < ctx.TierQ2 ? ctx.TierQ2 : ctx.TierQ3))
            : tgtQ;
        int remNextTier = Math.Max(0, nextTierQ - s.Quality);

        int basicPot = craft.StatLevel >= 31 ? 120 : 100;
        int carefulPot = craft.StatLevel >= 82 ? 180 : (craft.StatLevel >= 62 ? 150 : basicPot);
        int gwPot = craft.StatLevel >= 86 ? 360 : (craft.StatLevel >= 72 ? 300 : carefulPot);
        int ubBasicP = Math.Max(1, bp * basicPot / 100);
        int ubCarefulP = Math.Max(1, bp * carefulPot / 100);
        int veneGwP = Math.Max(1, bp * gwPot * 3 / 200);

        // [0..6] Progress features
        gOut[0] = MathF.Min(1.5f, (float)s.Progress / maxP);
        gOut[1] = (float)remP / maxP;
        gOut[2] = MathF.Min(25.0f, (float)remP / bp) / 25.0f;
        gOut[3] = MathF.Min(1.0f, (float)bp / maxP * 10.0f);
        gOut[4] = MathF.Min(15.0f, (remP + ubBasicP - 1) / ubBasicP) / 15.0f;
        gOut[5] = MathF.Min(15.0f, (remP + ubCarefulP - 1) / ubCarefulP) / 15.0f;
        gOut[6] = MathF.Min(10.0f, (remP + veneGwP - 1) / veneGwP) / 10.0f;

        // [7..21] Quality & Byregot exact lookahead features
        int hqPct = Calculations.GetHQChance(s.Quality * 100.0 / Math.Max(1, craft.CraftQualityMax));
        int byrPot = s.IQStacks > 0 ? Math.Min(300, 100 + 20 * s.IQStacks) : 0;
        int condQCurr = ConditionQuarters(s.Condition, craft.SplendorCosmic);
        int byrNow = byrPot > 0 ? Simulator.QualityIncrease(bq, byrPot, s.IQStacks, s.GreatStridesLeft > 0, s.InnovationLeft > 0, condQCurr) : 0;
        int byrGsNorm = byrPot > 0 ? Simulator.QualityIncrease(bq, byrPot, s.IQStacks, true, s.InnovationLeft > 1, 4) : 0;
        int byrGsInnoNorm = byrPot > 0 ? Simulator.QualityIncrease(bq, byrPot, s.IQStacks, true, true, 4) : 0;
        int byrQiCurr = byrPot > 0 ? Simulator.QualityIncrease(bq, byrPot, s.IQStacks, s.GreatStridesLeft > 0, true, condQCurr) : 0;
        int byrPoor = byrPot > 0 ? Simulator.QualityIncrease(bq, byrPot, s.IQStacks, true, s.InnovationLeft > 1, 2) : 0;
        int byrCpNow = Simulator.GetCPCost(s, Skills.ByregotsBlessing);
        bool quickInnoAvail = s.QuickInnoLeft > 0;

        float denomRq = Math.Max(1, remQ);
        gOut[7] = MathF.Min(1.5f, (float)s.Quality / tgtQ);
        gOut[8] = (float)remQ / tgtQ;
        gOut[9] = remQ <= 0 ? 1.0f : 0.0f;
        gOut[10] = hqPct / 100.0f;
        gOut[11] = MathF.Min(50.0f, (float)remQ / bq) / 50.0f;
        gOut[12] = MathF.Min(1.0f, (float)bq / tgtQ * 10.0f);
        gOut[13] = remQ <= 0 ? 1.0f : MathF.Min(2.0f, byrNow / denomRq);
        gOut[14] = (s.IQStacks > 0 && byrNow >= remQ) ? 1.0f : 0.0f;
        gOut[15] = remQ <= 0 ? 1.0f : MathF.Min(2.0f, byrGsNorm / denomRq);
        gOut[16] = (s.IQStacks > 0 && s.RemainingCP >= 56 && byrGsNorm >= remQ) ? 1.0f : 0.0f;
        gOut[17] = remQ <= 0 ? 1.0f : MathF.Min(2.0f, byrGsInnoNorm / denomRq);
        gOut[18] = (s.IQStacks > 0 && s.RemainingCP >= 74 && byrGsInnoNorm >= remQ) ? 1.0f : 0.0f;
        gOut[19] = remQ <= 0 ? 1.0f : MathF.Min(2.0f, byrQiCurr / denomRq);
        gOut[20] = (s.IQStacks > 0 && quickInnoAvail && s.InnovationLeft == 0 && s.RemainingCP >= byrCpNow && byrQiCurr >= remQ) ? 1.0f : 0.0f;
        gOut[21] = (s.IQStacks > 0 && byrPoor >= remQ) ? 1.0f : 0.0f;

        // [22..32] CP & durability features
        gOut[22] = (float)s.RemainingCP / maxC;
        gOut[23] = s.RemainingCP / 750.0f;
        gOut[24] = maxC / 750.0f;
        gOut[25] = (float)s.Durability / maxD;
        gOut[26] = s.Durability / 80.0f;
        gOut[27] = maxD / 80.0f;
        gOut[28] = s.Durability <= 10 ? 1.0f : 0.0f;
        gOut[29] = s.Durability <= 5 ? 1.0f : 0.0f;
        gOut[30] = s.RemainingCP >= 7 ? 1.0f : 0.0f;
        gOut[31] = s.RemainingCP >= 24 ? 1.0f : 0.0f;
        gOut[32] = s.RemainingCP >= 88 ? 1.0f : 0.0f;

        // [33..53] Buff timers & Markovian opener flag (channels 34 and 35 strictly zeroed for sunk-clock invariance)
        gOut[33] = (s.Index == 1 && s.PrevComboAction == Skills.None) ? 1.0f : 0.0f;
        gOut[34] = 0.0f;
        gOut[35] = 0.0f;
        gOut[36] = s.IQStacks / 10.0f;
        gOut[37] = s.IQStacks == 10 ? 1.0f : 0.0f;
        gOut[38] = s.IQStacks > 0 ? 1.0f : 0.0f;
        gOut[39] = s.WasteNotLeft / 8.0f;
        gOut[40] = s.WasteNotLeft > 0 ? 1.0f : 0.0f;
        gOut[41] = s.ManipulationLeft / 10.0f;
        gOut[42] = s.ManipulationLeft > 0 ? 1.0f : 0.0f;
        gOut[43] = s.InnovationLeft / 6.0f;
        gOut[44] = s.InnovationLeft > 0 ? 1.0f : 0.0f;
        gOut[45] = s.VenerationLeft / 6.0f;
        gOut[46] = s.VenerationLeft > 0 ? 1.0f : 0.0f;
        gOut[47] = s.GreatStridesLeft / 5.0f;
        gOut[48] = s.GreatStridesLeft > 0 ? 1.0f : 0.0f;
        gOut[49] = s.MuscleMemoryLeft / 7.0f;
        gOut[50] = s.FinalAppraisalLeft / 7.0f;
        gOut[51] = s.ExpedienceLeft > 0 ? 1.0f : 0.0f;
        gOut[52] = s.TrainedPerfectionAvailable ? 1.0f : 0.0f;
        gOut[53] = s.TrainedPerfectionActive ? 1.0f : 0.0f;

        // [54..63] Specialist, combo & recipe attributes
        gOut[54] = craft.Specialist ? 1.0f : 0.0f;
        gOut[55] = s.HeartAndSoulAvailable ? 1.0f : 0.0f;
        gOut[56] = s.HeartAndSoulActive ? 1.0f : 0.0f;
        gOut[57] = quickInnoAvail ? 1.0f : 0.0f;
        gOut[58] = s.CarefulObservationLeft / 3.0f;
        gOut[59] = s.PrevComboAction == Skills.BasicTouch ? 1.0f : 0.0f;
        gOut[60] = (s.PrevComboAction == Skills.StandardTouch) ? 1.0f : 0.0f;
        gOut[61] = s.PrevComboAction == Skills.Observe ? 1.0f : 0.0f;
        gOut[62] = craft.CraftExpert ? 1.0f : 0.0f;
        gOut[63] = craft.SplendorCosmic ? 1.0f : 0.0f;

        // [64..74] Current condition one-hot
        int condInt = (int)s.Condition;
        if (condInt >= 0 && condInt < NumConditions)
            gOut[64 + condInt] = 1.0f;

        // [75..85] Recipe condition probability distribution (regular index 0 = 1 - good - exc = 0.71)
        if (!craft.CraftExpert)
        {
            float gRate = craft.StatLevel >= 63 ? 0.25f : 0.20f;
            gOut[75] = 1.0f - gRate - 0.04f;
            gOut[76] = gRate;
            gOut[77] = 0.04f;
        }
        else
        {
            var odds = craft.ConditionOdds;
            int nCopy = Math.Min(NumConditions, odds.Length);
            for (int c = 0; c < nCopy; ++c)
                gOut[75 + c] = odds[c];
        }

        // [86..93] Economic mode, material weight & 3-tier threshold lookahead
        gOut[86] = ctx.IsCollectableMode ? 1.0f : 0.0f;
        gOut[87] = ctx.MaterialWeight;
        gOut[88] = s.Quality >= ctx.TierQ1 ? 1.0f : 0.0f;
        gOut[89] = s.Quality >= ctx.TierQ2 ? 1.0f : 0.0f;
        gOut[90] = s.Quality >= ctx.TierQ3 ? 1.0f : 0.0f;
        gOut[91] = MathF.Min(2.0f, (float)remNextTier / (bq * 25.0f));
        gOut[92] = (s.IQStacks > 0 && remNextTier > 0 && byrNow >= remNextTier) ? 1.0f : (remNextTier <= 0 ? 1.0f : 0.0f);
        gOut[93] = (s.IQStacks > 0 && s.RemainingCP >= 56 && remNextTier > 0 && byrGsNorm >= remNextTier) ? 1.0f : (remNextTier <= 0 ? 1.0f : 0.0f);

        // [94..99] Level & key trait unlock flags
        gOut[94] = craft.StatLevel / 100.0f;
        gOut[95] = craft.StatLevel >= 98 ? 1.0f : 0.0f;
        gOut[96] = craft.StatLevel >= 90 ? 1.0f : 0.0f;
        gOut[97] = craft.StatLevel >= 88 ? 1.0f : 0.0f;
        gOut[98] = craft.StatLevel >= 72 ? 1.0f : 0.0f;
        gOut[99] = Simulator.CanUseAction(craft, s, Skills.TrainedEye) ? 1.0f : 0.0f;

        // [100..101] Collectable tier-1/tier-2 normalized relative payout ratios (r1/r3, r2/r3)
        float rDen = MathF.Max(1e-6f, ctx.TierR3);
        gOut[100] = ctx.IsCollectableMode ? ctx.TierR1 / rDen : 0.0f;
        gOut[101] = ctx.IsCollectableMode ? ctx.TierR2 / rDen : 0.0f;

        // [102..103] Cosmic Exploration Stellar Steady Hand remaining charges & active buff steps
        gOut[102] = Math.Min(4, s.SteadyHandCharges) / 4.0f;
        gOut[103] = s.SteadyHandLeft / 3.0f;

        // [104..111] Physical stat-ratio, resource headroom & regime flags (channel 104 strictly zeroed for Markovian invariance)
        int minFinSteps = (remP + ubCarefulP - 1) / ubCarefulP;
        float minFinByrCp = Math.Max(1, minFinSteps * 7 + 24);
        int effDurPool = s.Durability + 5 * s.ManipulationLeft + (s.TrainedPerfectionActive ? 20 : 0);
        gOut[104] = 0.0f;
        gOut[105] = MathF.Min(1.5f, (float)remP / Math.Max(1, veneGwP * 3));
        gOut[106] = MathF.Min(2.5f, (float)bp / bq) / 2.5f;
        gOut[107] = MathF.Min(2.5f, s.RemainingCP / minFinByrCp) / 2.5f;
        gOut[108] = MathF.Min(2.0f, effDurPool / 80.0f);
        gOut[109] = gOut[75 + (int)Condition.Pliant] > 1e-6f ? 1.0f : 0.0f;
        gOut[110] = gOut[75 + (int)Condition.Malleable] > 1e-6f ? 1.0f : 0.0f;
        gOut[111] = (gOut[75 + (int)Condition.GoodOmen] > 1e-6f || gOut[75 + (int)Condition.Robust] > 1e-6f) ? 1.0f : 0.0f;

        // [112..117] v11 exact all-Normal deterministic full-quality finisher ceiling & synthesis-adjusted CP cliffs
        var simCraft = craft.CraftConditionProbabilities.Length > 0
            ? craft
            : craft with { CraftConditionProbabilities = craft.ConditionOdds };
        int activeAbsQTarget = ctx.IsCollectableMode ? nextTierQ : tgtQ;
        float denomAbsQ = Math.Max(1, activeAbsQTarget);
        int finResCp = (remP <= 0 || remP <= ubBasicP)
            ? 0
            : (remP <= ubCarefulP ? (craft.StatLevel >= 62 ? 7 : 0) : 18);
        bool curGuar = RLSafeShield.HasGuaranteedCompletion(simCraft, s);
        int curDetCeil = curGuar ? RLSafeShield.CalcDetFinisherCeiling(simCraft, s, activeAbsQTarget, bq) : 0;
        gOut[112] = (curGuar && curDetCeil >= activeAbsQTarget) ? 1.0f : 0.0f;
        gOut[113] = MathF.Min(1.5f, curDetCeil / denomAbsQ);
        gOut[114] = s.RemainingCP >= finResCp + 42 ? 1.0f : 0.0f;
        gOut[115] = s.RemainingCP >= finResCp + 56 ? 1.0f : 0.0f;
        gOut[116] = s.RemainingCP >= finResCp + 74 ? 1.0f : 0.0f;
        gOut[117] = s.RemainingCP >= finResCp + 99 ? 1.0f : 0.0f;

        // [118..123] v12 unclipped remaining-work invariant global features
        float denomRp = Math.Max(1, remP);
        float denomCp = Math.Max(1, s.RemainingCP);
        int activeQGoal = ctx.IsCollectableMode ? remNextTier : remQ;
        float denomActiveQ = Math.Max(1, activeQGoal);

        gOut[118] = MathF.Min(2.0f, (float)remP / (bp * 35.0f));
        gOut[119] = MathF.Min(2.0f, (float)remQ / (bq * 80.0f));
        gOut[120] = MathF.Min(2.0f, (float)remNextTier / (bq * 80.0f));
        gOut[121] = activeQGoal <= 0 ? 2.0f : MathF.Min(2.0f, (bq / denomActiveQ) * 40.0f);
        gOut[122] = Math.Max(0, maxD - s.Durability) / 80.0f;
        gOut[123] = activeQGoal <= 0 ? 1.5f : MathF.Min(1.5f, Math.Max(0, curDetCeil - s.Quality) / denomActiveQ);

        // [38 x 28] Per-action exact integer lookahead features
        for (int a = 0; a < NumActions; ++a)
        {
            var skill = ActionOrder[a];
            var af = aOut.Slice(a * ActionFeatDim, ActionFeatDim);
            bool valid = mOut[a] != 0;
            int dp = CalcExactProgress(craft, s, skill, bp);
            int dq = CalcExactQuality(craft, s, skill, bq);
            int cpc = Simulator.GetCPCost(s, skill);
            int dc = Simulator.GetDurabilityCost(s, skill);
            float sr = (float)Simulator.GetSuccessRate(s, skill);

            StepState pessS = s;
            bool safePost = false;
            if (valid && skill != Skills.AbandonCraft && !(!craft.CraftExpert && skill == Skills.RapidSynthesis) && curGuar)
            {
                pessS = RLSafeShield.PessimisticPostState(simCraft, s, skill);
                safePost = RLSafeShield.HasGuaranteedCompletion(simCraft, pessS);
            }

            af[0] = valid ? 1.0f : 0.0f;
            af[1] = remP > 0 ? MathF.Min(2.0f, dp / denomRp) : 0.0f;
            af[2] = MathF.Min(4.0f, (float)dp / bp) / 4.0f;
            af[3] = (remP > 0 && dp >= remP && s.FinalAppraisalLeft == 0) ? 1.0f : 0.0f;
            af[4] = (remP > dp && (remP - dp) <= ubCarefulP && (s.RemainingCP - cpc) >= 7) ? 1.0f : 0.0f;
            af[5] = (remP > dp && (remP - dp) <= ubBasicP) ? 1.0f : 0.0f;
            af[6] = activeQGoal > 0 ? MathF.Min(2.0f, dq / denomActiveQ) : 0.0f;
            af[7] = MathF.Min(6.0f, (float)dq / bq) / 6.0f;
            af[8] = (activeQGoal > 0 && dq >= activeQGoal) ? 1.0f : 0.0f;
            af[9] = MathF.Min(2.0f, cpc / denomCp);
            af[10] = cpc / 112.0f;
            af[11] = (float)dc / maxD;
            af[12] = sr;
            af[13] = ActionWaitSec[a] == 1 ? -1.0f : (ActionWaitSec[a] == 2 ? 0.0f : 1.0f);
            af[14] = safePost ? 1.0f : 0.0f;

            // [15..27] Real-time cost, 2-step Normal-orb Byregot foresight & deterministic finisher lock/CP reserves
            float postIqF = s.IQStacks / 10.0f;
            float nextByrFeat = activeQGoal <= 0 ? 1.5f : 0.0f;
            float postDurF = (float)s.Durability / maxD;
            float locksFullF = 0.0f;
            float pessCeilF = 0.0f;
            float succCeilF = 0.0f;
            float cpRes24 = 0.0f;
            float cpRes56 = 0.0f;
            float cpRes74 = 0.0f;
            float pessRemGainF = activeQGoal <= 0 ? 1.5f : 0.0f;
            float succRemGainF = activeQGoal <= 0 ? 1.5f : 0.0f;

            if (valid && skill != Skills.AbandonCraft)
            {
                StepState ps = RLSafeShield.DetStepSim(simCraft, s, skill);
                if (!curGuar || (!craft.CraftExpert && skill == Skills.RapidSynthesis))
                    pessS = RLSafeShield.PessimisticPostState(simCraft, s, skill);

                postIqF = (sr >= 0.999f ? ps.IQStacks : (sr * ps.IQStacks + (1.0f - sr) * pessS.IQStacks)) / 10.0f;
                postDurF = Math.Clamp((float)pessS.Durability / maxD, 0.0f, 1.5f);

                int nextAfterQ = ctx.IsCollectableMode
                    ? (ps.Quality < ctx.TierQ1 ? ctx.TierQ1 : (ps.Quality < ctx.TierQ2 ? ctx.TierQ2 : ctx.TierQ3))
                    : tgtQ;
                int remAfterQ = Math.Max(0, nextAfterQ - ps.Quality);
                if (remAfterQ <= 0 && sr >= 0.999f)
                {
                    nextByrFeat = 1.5f;
                }
                else if (ps.Durability > 0 && ps.IQStacks > 0 && ps.Progress < craft.CraftProgress)
                {
                    int byrCp = Simulator.GetCPCost(ps, Skills.ByregotsBlessing);
                    int byrQ = CalcExactQuality(craft, ps, Skills.ByregotsBlessing, bq);
                    bool survAfterByr = Simulator.CanUseAction(simCraft, ps, Skills.ByregotsBlessing)
                        && RLSafeShield.HasGuaranteedCompletion(simCraft, RLSafeShield.DetStepSim(simCraft, ps, Skills.ByregotsBlessing));
                    if (ps.RemainingCP >= byrCp && survAfterByr && byrQ >= remAfterQ)
                        nextByrFeat = sr * (1.0f + 0.5f * MathF.Min(1.0f, (float)(byrQ - remAfterQ) / bq));
                    else if (survAfterByr)
                        nextByrFeat = sr * 0.95f * MathF.Min(1.0f, (float)byrQ / Math.Max(1, remAfterQ));
                }

                int succCeil = RLSafeShield.CalcDetFinisherCeiling(simCraft, ps, activeAbsQTarget, bq);
                int pessCeil = sr >= 0.999f ? succCeil : (safePost ? RLSafeShield.CalcDetFinisherCeiling(simCraft, pessS, activeAbsQTarget, bq) : 0);
                succCeilF = MathF.Min(1.5f, succCeil / denomAbsQ);
                pessCeilF = MathF.Min(1.5f, pessCeil / denomAbsQ);
                pessRemGainF = activeQGoal <= 0 ? 1.5f : MathF.Min(1.5f, Math.Max(0, pessCeil - s.Quality) / denomActiveQ);
                succRemGainF = activeQGoal <= 0 ? 1.5f : MathF.Min(1.5f, Math.Max(0, succCeil - s.Quality) / denomActiveQ);
                locksFullF = (safePost && pessCeil >= activeAbsQTarget) ? 1.0f : 0.0f;

                int remPAfter = Math.Max(0, craft.CraftProgress - pessS.Progress);
                int resAfter = (remPAfter <= 0 || remPAfter <= ubBasicP)
                    ? 0
                    : (remPAfter <= ubCarefulP ? (craft.StatLevel >= 62 ? 7 : 0) : 18);
                cpRes24 = pessS.RemainingCP >= resAfter + 24 ? 1.0f : 0.0f;
                cpRes56 = pessS.RemainingCP >= resAfter + 56 ? 1.0f : 0.0f;
                cpRes74 = pessS.RemainingCP >= resAfter + 74 ? 1.0f : 0.0f;
            }

            af[15] = (float)((ActionRealSec[a] - 1.75) / 0.75);
            af[16] = ActionSkipsBuffTicks[a] ? 1.0f : 0.0f;
            af[17] = postIqF;
            af[18] = nextByrFeat;
            af[19] = postDurF;
            af[20] = locksFullF;
            af[21] = pessCeilF;
            af[22] = succCeilF;
            af[23] = cpRes24;
            af[24] = cpRes56;
            af[25] = cpRes74;
            af[26] = pessRemGainF;
            af[27] = succRemGainF;
        }
    }

    public static void ComputeValidMask(CraftState craft, StepState s, RLSceneContext ctx, Span<byte> outMask)
    {
        outMask.Clear();
        if (s.Progress >= craft.CraftProgress || s.Durability <= 0)
            return;

        int remProg = craft.CraftProgress - s.Progress;
        int bp = Math.Max(1, ExactBaseProgress(craft));
        var simCraft = craft.CraftConditionProbabilities.Length > 0
            ? craft
            : craft with { CraftConditionProbabilities = craft.ConditionOdds };
        bool curGuar = RLSafeShield.HasGuaranteedCompletion(simCraft, s);

        Span<byte> legal = stackalloc byte[NumActions];
        Span<byte> safe = stackalloc byte[NumActions];
        bool anySafe = false;

        for (int a = 0; a < NumActions; ++a)
        {
            var skill = ActionOrder[a];
            if (!Simulator.CanUseAction(craft, s, skill))
                continue;
            if (skill == Skills.FinalAppraisal && s.FinalAppraisalLeft > 0)
                continue;
            if (skill == Skills.Observe && s.ObserveCounter >= 2)
                continue;
            if (skill == Skills.GreatStrides && s.GreatStridesLeft >= 2)
                continue;
            if (skill == Skills.Innovation && s.InnovationLeft >= 3)
                continue;
            if (skill == Skills.Veneration && s.VenerationLeft >= 3)
                continue;
            if (skill is Skills.WasteNot or Skills.WasteNot2 && s.WasteNotLeft >= 3)
                continue;
            if (skill == Skills.Manipulation && s.ManipulationLeft >= 3)
                continue;
            if (skill == Skills.SteadyHand && (s.SteadyHandLeft >= 2 || (ctx.ReserveSteadyHandForFinalCraft && s.SteadyHandCharges <= 1)))
                continue;
            legal[a] = 1;

            if (skill == Skills.AbandonCraft)
            {
                if (!ctx.AllowAbandon)
                    continue;
                if (craft.CraftExpert || ctx.IsCollectableMode)
                {
                    int minQ = ctx.IsCollectableMode ? ctx.TierQ1 : craft.CraftQualityMax;
                    if (s.Quality < minQ || !curGuar)
                        safe[a] = 1;
                }
                else if (!curGuar)
                {
                    safe[a] = 1;
                }
                continue;
            }

            int dc = Simulator.GetDurabilityCost(s, skill);
            if (s.Durability - dc <= 0)
            {
                int pg = CalcExactProgress(craft, s, skill, bp);
                if (pg >= remProg && s.FinalAppraisalLeft == 0 && Simulator.GetSuccessRate(s, skill) >= 1.0)
                {
                    safe[a] = 1;
                    anySafe = true;
                }
            }
            else
            {
                safe[a] = 1;
                anySafe = true;
            }
        }

        if (anySafe)
            safe.CopyTo(outMask);
        else
            legal.CopyTo(outMask);

        // Step-1 opener pruning: restrict to {TrainedEye, MuscleMemory (if it won't 1-shot finish at 0 quality), Reflect}
        if (s.Index == 1 && s.PrevComboAction == Skills.None && s.Durability > 10 && craft.StatLevel >= 69)
        {
            int qGoal = ctx.IsCollectableMode ? ctx.TierQ3 : craft.CraftQualityMax;
            if (s.Quality < qGoal)
            {
                Span<byte> step1Mask = stackalloc byte[NumActions];
                bool anyS1 = false;
                const int idxTrainedEye = 20;
                const int idxMuMe = 5;
                const int idxReflect = 14;
                if (outMask[idxTrainedEye] != 0)
                {
                    step1Mask[idxTrainedEye] = 1;
                    anyS1 = true;
                }
                else
                {
                    if (outMask[idxMuMe] != 0 && CalcExactProgress(craft, s, Skills.MuscleMemory, bp) < remProg)
                    {
                        step1Mask[idxMuMe] = 1;
                        anyS1 = true;
                    }
                    if (outMask[idxReflect] != 0)
                    {
                        step1Mask[idxReflect] = 1;
                        anyS1 = true;
                    }
                }
                if (anyS1)
                    step1Mask.CopyTo(outMask);
            }
        }

        if (ctx.UseSafetyShield && curGuar)
        {
            Span<byte> shielded = stackalloc byte[NumActions];
            bool anyShielded = false;

            for (int a = 0; a < NumActions; ++a)
            {
                if (outMask[a] == 0)
                    continue;
                var skill = ActionOrder[a];
                if (skill == Skills.AbandonCraft)
                    continue;
                if (!craft.CraftExpert && skill == Skills.RapidSynthesis)
                    continue;
                var post = RLSafeShield.PessimisticPostState(simCraft, s, skill);
                if (RLSafeShield.HasGuaranteedCompletion(simCraft, post))
                {
                    shielded[a] = 1;
                    anyShielded = true;
                }
            }

            if (anyShielded)
                shielded.CopyTo(outMask);
        }
    }

    private int RunMonteCarloLookahead(
        CraftState simCraft,
        StepState rootStep,
        RLSceneContext ctx,
        double rootElapsedRealSec,
        bool isStep1Binary,
        ReadOnlySpan<int> cands,
        ReadOnlySpan<float> rootProbs,
        int numRollouts,
        out float bestTotalScore,
        out float bestRawMean,
        out float bestRawSe)
    {
        // Full-terminal Critic-free paired CRN rollout (aligned with SynthZero v13 C++ inference MCTS)
        const int horizon = 100;
        const int streamLen = 64;
        int mTotal = Math.Max(8, numRollouts);
        int nC = cands.Length;

        // Strictly Markovian state-seeded RNG (independent of step index or sunk elapsed time)
        ulong seed = ((ulong)(uint)rootStep.Progress * 2654435761UL)
            ^ ((ulong)(uint)rootStep.Quality * 40503UL)
            ^ ((ulong)(uint)(rootStep.RemainingCP * 131 + rootStep.Durability * 31 + (int)rootStep.Condition * 7))
            ^ ((ulong)(uint)(rootStep.IQStacks * 19 + rootStep.InnovationLeft * 53 + rootStep.ManipulationLeft * 97 + rootStep.SteadyHandLeft * 211));
        var rng = new Random((int)(seed & 0x7FFFFFFF));

        var condStreams = new float[mTotal * streamLen];
        var succStreams = new float[mTotal * streamLen];
        var perm1 = new int[mTotal];
        for (int m = 0; m < mTotal; ++m) perm1[m] = m;
        for (int i = mTotal - 1; i > 0; --i)
        {
            int j = rng.Next(i + 1);
            (perm1[i], perm1[j]) = (perm1[j], perm1[i]);
        }
        for (int m = 0; m < mTotal; ++m)
        {
            int off = m * streamLen;
            condStreams[off] = (m + (float)rng.NextDouble()) / mTotal;
            condStreams[off + 1] = (perm1[m] + (float)rng.NextDouble()) / mTotal;
            for (int t = 2; t < streamLen; ++t) condStreams[off + t] = (float)rng.NextDouble();
            succStreams[off] = (((m * 7) % mTotal) + (float)rng.NextDouble()) / mTotal;
            for (int t = 1; t < streamLen; ++t) succStreams[off + t] = (float)rng.NextDouble();
        }

        var featCtx = _actDim >= 15 ? (ctx with { UseSafetyShield = false }) : ctx;
        var gBuf = new float[GlobalFeatDim];
        var aBuf = new float[NumActions * ActionFeatDim];
        var mBuf = new byte[NumActions];
        var lBuf = new float[NumActions];

        double RunSingleStream(int candIdx, int mIdx)
        {
            if (candIdx == 36) // AbandonCraft
                return -0.05 * (rootElapsedRealSec + 1.0);

            int off = mIdx * streamLen;
            int stepIdx = 0;
            int rerollIdx = 0;
            ulong ovSeed = seed ^ ((ulong)(uint)mIdx * 0x9E3779B97F4A7C15UL);
            var ovRng = new Random((int)(ovSeed & 0x7FFFFFFF));

            (StepState nxt, double dt) DrawStep(StepState curS, int actIdx)
            {
                float sr = stepIdx < streamLen ? succStreams[off + stepIdx] : (float)ovRng.NextDouble();
                stepIdx++;
                float cr = 0.999999f;
                if (ActionRerollsCondition[actIdx])
                {
                    cr = rerollIdx < streamLen ? condStreams[off + rerollIdx] : (float)ovRng.NextDouble();
                    rerollIdx++;
                }
                var (_, ns) = Simulator.Execute(simCraft, curS, ActionOrder[actIdx], sr, cr);
                return (ns, ActionRealSec[actIdx]);
            }

            var (cur, dt0) = DrawStep(rootStep, candIdx);
            double elSec = rootElapsedRealSec + dt0;
            int depth = 1;

            while (depth < horizon && cur.Progress < simCraft.CraftProgress && cur.Durability > 0)
            {
                ExtractFeatures(simCraft, cur, featCtx, gBuf, aBuf, mBuf);
                ForwardSingle(gBuf, aBuf, mBuf, lBuf);
                if (ctx.UseSafetyShield && _actDim >= 15)
                {
                    bool anySafe = false;
                    for (int a = 0; a < NumActions; ++a)
                        if (mBuf[a] != 0 && aBuf[a * ActionFeatDim + 14] > 0.5f) { anySafe = true; break; }
                    if (anySafe)
                    {
                        for (int a = 0; a < NumActions; ++a)
                            if (mBuf[a] != 0 && aBuf[a * ActionFeatDim + 14] < 0.5f) { mBuf[a] = 0; lBuf[a] = -1e9f; }
                    }
                }
                int nextAct = ArgMaxMaskedNonAbandon(lBuf, mBuf);
                if (nextAct < 0)
                    break;
                var (nxt, dt) = DrawStep(cur, nextAct);
                cur = nxt;
                elSec += dt;
                ++depth;
            }

            return EvaluateTerminalUtility(simCraft, cur, ctx, elSec);
        }

        // Sequential Halving: evaluate M/2 paired streams across all candidates, then finish M streams on top finalists + base
        int m1 = (nC > 2 && mTotal >= 16) ? (mTotal / 2) : mTotal;
        var scores = new double[nC][];
        for (int k = 0; k < nC; ++k) scores[k] = new double[mTotal];
        var meanP1 = new double[nC];

        var order = new int[mTotal];
        int wp = 0;
        for (int m = 0; m < mTotal; m += 2) order[wp++] = m;
        for (int m = 1; m < mTotal; m += 2) order[wp++] = m;

        const double priorLogWeight = 0.025;
        for (int k = 0; k < nC; ++k)
        {
            double sAcc = 0.0;
            for (int si = 0; si < m1; ++si)
            {
                int m = order[si];
                double v = RunSingleStream(cands[k], m);
                scores[k][m] = v;
                sAcc += v;
            }
            meanP1[k] = sAcc / m1 + priorLogWeight * Math.Log(Math.Max(1e-5, rootProbs[cands[k]]));
        }

        var finalists = new List<int>(nC);
        if (m1 < mTotal)
        {
            var idx = new int[nC];
            for (int k = 0; k < nC; ++k) idx[k] = k;
            Array.Sort(idx, (a, b) => meanP1[b].CompareTo(meanP1[a]));
            finalists.Add(idx[0]);
            if (nC >= 2) finalists.Add(idx[1]);
            if (!finalists.Contains(0)) finalists.Add(0);
            foreach (int k in finalists)
            {
                for (int si = m1; si < mTotal; ++si)
                {
                    int m = order[si];
                    scores[k][m] = RunSingleStream(cands[k], m);
                }
            }
        }
        else
        {
            for (int k = 0; k < nC; ++k) finalists.Add(k);
        }

        var fullMean = new double[nC];
        foreach (int k in finalists)
        {
            double acc = 0.0;
            for (int m = 0; m < mTotal; ++m) acc += scores[k][m];
            fullMean[k] = acc / mTotal;
        }

        // Paired-SE LCB gate: challengers only override RL-Fast (baseK = 0) when statistically verified
        int baseK = 0;
        int bestK = baseK;
        double bestRegScore = fullMean[baseK] + priorLogWeight * Math.Log(Math.Max(1e-5, rootProbs[cands[baseK]]));
        foreach (int k in finalists)
        {
            if (k == baseK) continue;
            double meanDiff = fullMean[k] - fullMean[baseK];
            double varAcc = 0.0;
            for (int m = 0; m < mTotal; ++m)
            {
                double d = (scores[k][m] - scores[baseK][m]) - meanDiff;
                varAcc += d * d;
            }
            double seDiff = Math.Sqrt(varAcc / Math.Max(1, mTotal * (mTotal - 1)));
            double priorBonus = priorLogWeight * (
                Math.Log(Math.Max(1e-5, rootProbs[cands[k]])) -
                Math.Log(Math.Max(1e-5, rootProbs[cands[baseK]])));
            double effZ = isStep1Binary ? (!simCraft.CraftExpert ? 0.25 : 1.45) : 1.45;
            if (!isStep1Binary && rootProbs[cands[k]] < 0.03f)
                effZ += 0.25;

            if (meanDiff + priorBonus > effZ * seDiff)
            {
                double candReg = fullMean[k] + priorLogWeight * Math.Log(Math.Max(1e-5, rootProbs[cands[k]]));
                if (candReg > bestRegScore)
                {
                    bestRegScore = candReg;
                    bestK = k;
                }
            }
        }

        double varBest = 0.0;
        for (int m = 0; m < mTotal; ++m)
        {
            double d = scores[bestK][m] - fullMean[bestK];
            varBest += d * d;
        }
        bestRawMean = (float)fullMean[bestK];
        bestRawSe = (float)Math.Sqrt(varBest / Math.Max(1, mTotal * (mTotal - 1)));
        bestTotalScore = (float)bestRegScore;
        return cands[bestK];
    }

    private static double EvaluateTerminalUtility(CraftState craft, StepState fin, RLSceneContext ctx, double elapsedRealSec)
    {
        const double timeWeight = 0.05;
        if (fin.Progress < craft.CraftProgress)
            return 0.0 - timeWeight * elapsedRealSec;

        double wMat = ctx.MaterialWeight;
        if (ctx.IsCollectableMode)
        {
            bool isMustFillCliff = ctx.TierQ1 >= ctx.TierQ3;
            if (fin.Quality < ctx.TierQ1)
            {
                double baseFail = 0.0 - timeWeight * elapsedRealSec;
                if (isMustFillCliff && ctx.TierQ3 > 0)
                {
                    double qr = Math.Clamp((double)fin.Quality / ctx.TierQ3, 0.0, 1.0);
                    baseFail += 0.50 * (qr * qr * qr);
                }
                return baseFail;
            }

            double cMat = 3.0 + 42.0 * wMat * wMat;
            double vTurnin = 15.0 + 18.0 * wMat;
            const double bT3 = 2.8;
            if (fin.Quality >= ctx.TierQ3)
                return cMat + vTurnin * 1.0 + bT3 - timeWeight * elapsedRealSec;

            double rDen = Math.Max(1e-6, ctx.TierR3);
            double y1 = Math.Clamp(ctx.TierR1 / rDen, 0.0, 1.0);
            double y2 = Math.Clamp(ctx.TierR2 / rDen, y1, 1.0);
            if (fin.Quality >= ctx.TierQ2)
            {
                double gap23 = vTurnin * Math.Max(0.0, 1.0 - y2) + bT3;
                double frac23 = (double)(fin.Quality - ctx.TierQ2) / Math.Max(1, ctx.TierQ3 - ctx.TierQ2);
                double subRamp = 0.45 * gap23 * (frac23 * frac23);
                return cMat + vTurnin * y2 + subRamp - timeWeight * elapsedRealSec;
            }
            double gap12 = vTurnin * Math.Max(0.0, y2 - y1);
            double frac12 = (double)(fin.Quality - ctx.TierQ1) / Math.Max(1, ctx.TierQ2 - ctx.TierQ1);
            double subRamp12 = 0.40 * gap12 * (frac12 * frac12);
            return cMat + vTurnin * y1 + subRamp12 - timeWeight * elapsedRealSec;
        }
        else
        {
            int tgtQ = Math.Max(1, craft.CraftQualityMax);
            double qFrac = Math.Min(1.0, (double)fin.Quality / tgtQ);
            double q3 = qFrac * qFrac * qFrac;
            double topRamp = 2.5 * q3 * q3;
            double hqYield = Calculations.GetHQChance(fin.Quality * 100.0 / tgtQ) / 100.0;
            double cMat = 3.0 + 36.0 * wMat * wMat;
            double vItem = 12.0 + 20.0 * wMat;
            double bFull = fin.Quality >= tgtQ ? (4.0 + 14.0 * wMat) : 0.0;
            return (1.5 + 0.12 * cMat) + 1.8 * qFrac + topRamp + (0.88 * cMat + vItem) * hqYield + bFull - timeWeight * elapsedRealSec;
        }
    }

    public static int ExactBaseProgress(CraftState craft)
    {
        double bv = craft.StatCraftsmanship * 10.0 / Math.Max(1, craft.CraftProgressDivider) + 2.0;
        int cRlvl = LevelToRlvl(craft.StatLevel);
        int rRlvl = craft.LevelTable.RowId > 0 ? (int)craft.LevelTable.RowId : LevelToRlvl(craft.CraftLevel);
        if (cRlvl <= rRlvl)
        {
            float f32 = (float)(bv * craft.CraftProgressModifier * (double)0.01f);
            return (int)MathF.Floor(f32);
        }
        return (int)Math.Floor(bv);
    }

    public static int ExactBaseQuality(CraftState craft)
    {
        double bv = craft.StatControl * 10.0 / Math.Max(1, craft.CraftQualityDivider) + 35.0;
        int cRlvl = LevelToRlvl(craft.StatLevel);
        int rRlvl = craft.LevelTable.RowId > 0 ? (int)craft.LevelTable.RowId : LevelToRlvl(craft.CraftLevel);
        if (cRlvl <= rRlvl)
        {
            float f32 = (float)(bv * craft.CraftQualityModifier * (double)0.01f);
            return (int)MathF.Floor(f32);
        }
        return (int)Math.Floor(bv);
    }

    private static int CalcExactProgress(CraftState craft, StepState s, Skills action, int bp)
    {
        int potency = action switch
        {
            Skills.BasicSynthesis => craft.StatLevel >= 31 ? 120 : 100,
            Skills.CarefulSynthesis => craft.StatLevel >= 82 ? 180 : 150,
            Skills.PrudentSynthesis => 180,
            Skills.RapidSynthesis => craft.StatLevel >= 63 ? 500 : 250,
            Skills.Groundwork => (s.TrainedPerfectionActive || s.Durability >= Simulator.GetDurabilityCost(s, action))
                ? (craft.StatLevel >= 86 ? 360 : 300)
                : (craft.StatLevel >= 86 ? 180 : 150),
            Skills.MuscleMemory => 300,
            Skills.IntensiveSynthesis => 400,
            Skills.DelicateSynthesis => craft.StatLevel >= 94 ? 150 : 100,
            _ => 0,
        };
        if (potency == 0) return 0;
        return Simulator.ProgressIncrease(bp, potency, s.MuscleMemoryLeft > 0, s.VenerationLeft > 0, s.Condition == Condition.Malleable);
    }

    private static int CalcExactQuality(CraftState craft, StepState s, Skills action, int bq)
    {
        if (action == Skills.TrainedEye)
            return Math.Max(0, craft.CraftQualityMax - s.Quality);
        int potency = action switch
        {
            Skills.BasicTouch or Skills.PrudentTouch or Skills.HastyTouch or Skills.TrainedFinesse or Skills.RefinedTouch or Skills.DelicateSynthesis => 100,
            Skills.StandardTouch => 125,
            Skills.AdvancedTouch or Skills.PreciseTouch or Skills.DaringTouch => 150,
            Skills.PreparatoryTouch => 200,
            Skills.Reflect => 300,
            Skills.ByregotsBlessing => s.IQStacks > 0 ? Math.Min(300, 100 + 20 * s.IQStacks) : 0,
            _ => 0,
        };
        if (potency == 0) return 0;
        return Simulator.QualityIncrease(bq, potency, s.IQStacks, s.GreatStridesLeft > 0, s.InnovationLeft > 0, ConditionQuarters(s.Condition, craft.SplendorCosmic));
    }

    private static int ConditionQuarters(Condition c, bool relicBonus) => c switch
    {
        Condition.Good => relicBonus ? 7 : 6,
        Condition.Excellent => 16,
        Condition.Poor => 2,
        _ => 4,
    };

    private static int LevelToRlvl(int lvl) => lvl switch
    {
        >= 100 => 690, 99 => 685, 98 => 680, 97 => 675, 96 => 670,
        95 => 665, 94 => 660, 93 => 650, 92 => 640, 91 => 630,
        90 => 560, >= 81 => 517 + (lvl - 81) * 5,
        80 => 430, >= 71 => 390 + (lvl - 71) * 4,
        70 => 290, 60 => 150, 50 => 50,
        _ => Math.Max(1, lvl),
    };

    private static void SoftmaxMasked(
        ReadOnlySpan<float> logits,
        ReadOnlySpan<byte> mask,
        Span<float> probs,
        out int bestIdx,
        out float bestProb,
        out int validCount)
    {
        probs.Clear();
        bestIdx = 0;
        bestProb = 0f;
        validCount = 0;

        float maxL = -1e30f;
        for (int a = 0; a < NumActions; ++a)
        {
            if (mask[a] != 0)
            {
                ++validCount;
                if (logits[a] > maxL)
                    maxL = logits[a];
            }
        }
        if (validCount == 0)
            return;

        float sum = 0f;
        for (int a = 0; a < NumActions; ++a)
        {
            if (mask[a] != 0)
            {
                float e = MathF.Exp(logits[a] - maxL);
                probs[a] = e;
                sum += e;
            }
        }

        float inv = 1.0f / MathF.Max(1e-12f, sum);
        for (int a = 0; a < NumActions; ++a)
        {
            if (mask[a] != 0)
            {
                probs[a] *= inv;
                if (probs[a] > bestProb)
                {
                    bestProb = probs[a];
                    bestIdx = a;
                }
            }
        }
    }

    private static int PickTopCandidates(
        ReadOnlySpan<float> probs,
        ReadOnlySpan<byte> mask,
        int bestIdx,
        float bestProb,
        Span<int> outTop)
    {
        outTop[0] = bestIdx;
        int cnt = 1;
        float minCandProb = MathF.Max(0.025f, 0.12f * bestProb);

        int second = -1, third = -1;
        float pSecond = -1f, pThird = -1f;
        for (int a = 0; a < NumActions; ++a)
        {
            if (a == bestIdx || mask[a] == 0 || probs[a] < minCandProb)
                continue;
            if (probs[a] > pSecond)
            {
                pThird = pSecond;
                third = second;
                pSecond = probs[a];
                second = a;
            }
            else if (probs[a] > pThird)
            {
                pThird = probs[a];
                third = a;
            }
        }

        if (second >= 0) outTop[cnt++] = second;
        if (third >= 0 && cnt < outTop.Length) outTop[cnt++] = third;
        return cnt;
    }

    private static int ArgMaxMaskedNonAbandon(ReadOnlySpan<float> logits, ReadOnlySpan<byte> mask)
    {
        const int idxAbandon = 36;
        int best = -1;
        float bestVal = -1e30f;
        for (int a = 0; a < NumActions; ++a)
        {
            if (a == idxAbandon) continue;
            if (mask[a] != 0 && logits[a] > bestVal)
            {
                bestVal = logits[a];
                best = a;
            }
        }
        if (best < 0 && mask[idxAbandon] != 0)
            return idxAbandon;
        return best;
    }

    private static float[] ReadFloatArray(BinaryReader br, int count)
    {
        byte[] raw = br.ReadBytes(count * sizeof(float));
        if (raw.Length != count * sizeof(float))
            throw new EndOfStreamException("RL weight file unexpectedly truncated");
        var arr = new float[count];
        Buffer.BlockCopy(raw, 0, arr, 0, raw.Length);
        return arr;
    }

    private static float SiLU(float x) => x / (1.0f + MathF.Exp(-x));

    private static void SiLUInPlace(Span<float> x)
    {
        for (int i = 0; i < x.Length; ++i)
            x[i] = x[i] / (1.0f + MathF.Exp(-x[i]));
    }

    public static double RealSecondsOf(Skills skill)
    {
        for (int i = 0; i < NumActions; ++i)
        {
            if (ActionOrder[i] == skill)
                return ActionRealSec[i];
        }
        return 2.50;
    }

    public static int MacroWaitSecondsOf(Skills skill)
    {
        for (int i = 0; i < NumActions; ++i)
        {
            if (ActionOrder[i] == skill)
                return ActionWaitSec[i];
        }
        return 3;
    }
}
