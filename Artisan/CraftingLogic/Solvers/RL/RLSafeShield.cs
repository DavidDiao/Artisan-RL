using Artisan.CraftingLogic.CraftData;
using Artisan.RawInformation.Character;
using System;

namespace Artisan.CraftingLogic.Solvers.RL;

/// <summary>
/// Exact 100% deterministic safe-completion shield:
/// Verifies that a state (or pessimistic post-action state, treating RNG actions as failed and
/// unknown next conditions as Normal) still has at least one valid path using only 100% success-rate
/// actions to finish Progress.
/// </summary>
internal static class RLSafeShield
{
    private static readonly Skills[] GuaranteedFinishers =
    [
        Skills.BasicSynthesis,
        Skills.CarefulSynthesis,
        Skills.PrudentSynthesis,
        Skills.Groundwork,
        Skills.MuscleMemory,
        Skills.IntensiveSynthesis,
    ];

    public static bool HasGuaranteedCompletion(CraftState craft, StepState s)
    {
        if (s.Progress >= craft.CraftProgress)
            return true;
        if (s.Durability <= 0)
            return false;

        int rem0 = craft.CraftProgress - s.Progress;
        if (s.FinalAppraisalLeft == 0)
        {
            foreach (var a in GuaranteedFinishers)
            {
                if (Simulator.CanUseAction(craft, s, a) && Simulator.CalculateProgress(craft, s, a) >= rem0)
                    return true;
            }
        }

        // Ensure CraftConditionProbabilities is non-null for simulation rollouts without random procs
        var detCraft = craft.CraftConditionProbabilities.Length > 0
            ? craft
            : craft with { CraftConditionProbabilities = craft.ConditionOdds };

        for (int strat = 0; strat < 2; ++strat)
        {
            var cur = s;
            for (int step = 0; step < 30; ++step)
            {
                if (cur.Progress >= detCraft.CraftProgress)
                    return true;
                if (cur.Durability <= 0)
                    break;

                int rem = detCraft.CraftProgress - cur.Progress;
                if (cur.FinalAppraisalLeft == 0)
                {
                    foreach (var a in GuaranteedFinishers)
                    {
                        if (Simulator.CanUseAction(detCraft, cur, a) && Simulator.CalculateProgress(detCraft, cur, a) >= rem)
                            return true;
                    }
                }
                else
                {
                    if (cur.FinalAppraisalLeft == 1 && Simulator.CanUseAction(detCraft, cur, Skills.Observe) &&
                        Simulator.CalculateProgress(detCraft, cur, Skills.BasicSynthesis) >= rem)
                    {
                        cur = StepDeterministicNormal(detCraft, cur, Skills.Observe, forceFail: false);
                        continue;
                    }
                    if (Simulator.CanUseAction(detCraft, cur, Skills.BasicSynthesis) &&
                        cur.Durability > Simulator.GetDurabilityCost(cur, Skills.BasicSynthesis) &&
                        Simulator.CalculateProgress(detCraft, cur, Skills.BasicSynthesis) >= rem)
                    {
                        cur = StepDeterministicNormal(detCraft, cur, Skills.BasicSynthesis, forceFail: false);
                        continue;
                    }
                }

                Skills pick = Skills.None;
                if (cur.Index == 1 && Simulator.CanUseAction(detCraft, cur, Skills.MuscleMemory) &&
                    cur.Durability > Simulator.GetDurabilityCost(cur, Skills.MuscleMemory))
                {
                    pick = Skills.MuscleMemory;
                }
                else if (cur.TrainedPerfectionActive && Simulator.CanUseAction(detCraft, cur, Skills.Groundwork))
                {
                    if (cur.VenerationLeft == 0 && Simulator.CanUseAction(detCraft, cur, Skills.Veneration) &&
                        cur.RemainingCP >= Simulator.GetCPCost(cur, Skills.Veneration) + 18)
                        pick = Skills.Veneration;
                    else
                        pick = Skills.Groundwork;
                }
                else if (strat == 1 && cur.Durability <= 25 && Simulator.CanUseAction(detCraft, cur, Skills.ImmaculateMend))
                {
                    pick = Skills.ImmaculateMend;
                }
                else if (strat == 1 && cur.ManipulationLeft == 0 && cur.Durability <= detCraft.CraftDurability - 10 &&
                         Simulator.CanUseAction(detCraft, cur, Skills.Manipulation) &&
                         cur.RemainingCP >= Simulator.GetCPCost(cur, Skills.Manipulation) + 18)
                {
                    pick = Skills.Manipulation;
                }
                else if (cur.Durability <= 10)
                {
                    if (cur.TrainedPerfectionAvailable && !cur.TrainedPerfectionActive &&
                        Simulator.CanUseAction(detCraft, cur, Skills.TrainedPerfection) && cur.RemainingCP >= 18)
                        pick = Skills.TrainedPerfection;
                    else if (cur.Durability > Simulator.GetDurabilityCost(cur, Skills.PrudentSynthesis) &&
                             Simulator.CanUseAction(detCraft, cur, Skills.PrudentSynthesis))
                        pick = Skills.PrudentSynthesis;
                    else if (Simulator.CanUseAction(detCraft, cur, Skills.ImmaculateMend))
                        pick = Skills.ImmaculateMend;
                    else if (Simulator.CanUseAction(detCraft, cur, Skills.MastersMend))
                        pick = Skills.MastersMend;
                    else if (cur.ManipulationLeft > 0 && Simulator.CanUseAction(detCraft, cur, Skills.Observe))
                        pick = Skills.Observe;
                    else if (cur.ManipulationLeft == 0 && Simulator.CanUseAction(detCraft, cur, Skills.Manipulation) &&
                             cur.RemainingCP >= Simulator.GetCPCost(cur, Skills.Manipulation) + 7)
                        pick = Skills.Manipulation;
                }
                else
                {
                    if (cur.TrainedPerfectionAvailable && !cur.TrainedPerfectionActive &&
                        Simulator.CanUseAction(detCraft, cur, Skills.TrainedPerfection) && cur.RemainingCP >= 18)
                        pick = Skills.TrainedPerfection;
                    else if (cur.VenerationLeft == 0 && Simulator.CanUseAction(detCraft, cur, Skills.Veneration) &&
                             cur.RemainingCP >= Simulator.GetCPCost(cur, Skills.Veneration) + 7)
                        pick = Skills.Veneration;
                    else if (Simulator.CanUseAction(detCraft, cur, Skills.Groundwork) &&
                             cur.Durability > Simulator.GetDurabilityCost(cur, Skills.Groundwork))
                        pick = Skills.Groundwork;
                    else if (Simulator.CanUseAction(detCraft, cur, Skills.PrudentSynthesis) &&
                             cur.Durability > Simulator.GetDurabilityCost(cur, Skills.PrudentSynthesis))
                        pick = Skills.PrudentSynthesis;
                    else if (Simulator.CanUseAction(detCraft, cur, Skills.CarefulSynthesis) &&
                             cur.Durability > Simulator.GetDurabilityCost(cur, Skills.CarefulSynthesis))
                        pick = Skills.CarefulSynthesis;
                    else if (Simulator.CanUseAction(detCraft, cur, Skills.BasicSynthesis) &&
                             cur.Durability > Simulator.GetDurabilityCost(cur, Skills.BasicSynthesis))
                        pick = Skills.BasicSynthesis;
                }

                if (pick == Skills.None)
                    break;

                cur = StepDeterministicNormal(detCraft, cur, pick, forceFail: false);
            }

            if (cur.Progress >= detCraft.CraftProgress)
                return true;
        }

        return false;
    }

    public static StepState PessimisticPostState(CraftState craft, StepState s, Skills action)
    {
        bool canFail = Simulator.GetSuccessRate(s, action) < 1.0;
        var (_, next) = Simulator.Execute(craft, s, action, canFail ? 0.9999f : 0.0f, 0.9999f);
        // Preserve condition on non-advancing actions and deterministic transitions (GoodOmen->Good, Robust->Sturdy, Excellent->Poor); conservatively assume Normal otherwise
        next.Condition = DetNextCondition(craft, s.Condition, action);
        return next;
    }

    public static StepState DetStepSim(CraftState craft, StepState s, Skills action)
    {
        var (_, next) = Simulator.Execute(craft, s, action, 0.0f, 0.9999f);
        next.Condition = DetNextCondition(craft, s.Condition, action);
        return next;
    }

    private static Condition DetNextCondition(CraftState craft, Condition curCond, Skills action)
    {
        if (action is Skills.FinalAppraisal or Skills.HeartAndSoul or Skills.QuickInnovation or Skills.MaterialMiracle or Skills.AbandonCraft)
            return curCond;
        if (curCond == Condition.Excellent)
            return Condition.Poor;
        if (curCond == Condition.GoodOmen)
            return Condition.Good;
        if (curCond == Condition.Robust)
            return Condition.Sturdy;
        return Condition.Normal;
    }

    public static int CalcDetByregotFinisher(CraftState craft, StepState s0)
    {
        if (s0.Progress >= craft.CraftProgress)
            return s0.Durability >= 0 ? s0.Quality : 0;
        if (s0.Durability <= 0)
            return 0;

        int bestQ = HasGuaranteedCompletion(craft, s0) ? s0.Quality : 0;
        if (s0.IQStacks <= 0)
            return bestQ;

        void TrySeq(ReadOnlySpan<Skills> seq)
        {
            var cur = s0;
            foreach (var a in seq)
            {
                if (!Simulator.CanUseAction(craft, cur, a) || Simulator.GetSuccessRate(cur, a) < 0.999)
                    return;
                cur = DetStepSim(craft, cur, a);
                if (cur.Durability <= 0 && cur.Progress < craft.CraftProgress)
                    return;
            }
            if (cur.Quality > bestQ && HasGuaranteedCompletion(craft, cur))
                bestQ = cur.Quality;
        }

        // Evaluate highest-potency buff combinations first
        if (s0.GreatStridesLeft == 0 && s0.InnovationLeft <= 1)
        {
            if (s0.QuickInnoLeft > 0 && s0.InnovationLeft == 0)
                TrySeq([Skills.GreatStrides, Skills.QuickInnovation, Skills.ByregotsBlessing]);
            TrySeq([Skills.GreatStrides, Skills.Innovation, Skills.ByregotsBlessing]);
            if (s0.InnovationLeft == 0)
                TrySeq([Skills.Innovation, Skills.GreatStrides, Skills.ByregotsBlessing]);
        }
        if (s0.GreatStridesLeft == 0)
            TrySeq([Skills.GreatStrides, Skills.ByregotsBlessing]);
        if (s0.InnovationLeft == 0 && s0.QuickInnoLeft > 0)
            TrySeq([Skills.QuickInnovation, Skills.ByregotsBlessing]);
        if (s0.InnovationLeft == 0)
            TrySeq([Skills.Innovation, Skills.ByregotsBlessing]);
        TrySeq([Skills.ByregotsBlessing]);
        if (s0.Condition == Condition.Poor && s0.RemainingCP >= 31)
            TrySeq([Skills.Observe, Skills.ByregotsBlessing]);

        return bestQ;
    }

    public static int CalcDetFinisherCeiling(CraftState craft, StepState st, int qGoal, int bq)
    {
        if (st.Progress >= craft.CraftProgress)
            return st.Durability >= 0 ? st.Quality : 0;
        if (st.Durability <= 0)
            return 0;
        if (st.Quality >= qGoal)
            return HasGuaranteedCompletion(craft, st) ? st.Quality : 0;
        if (st.IQStacks <= 0)
            return HasGuaranteedCompletion(craft, st) ? st.Quality : 0;

        int bestQ = CalcDetByregotFinisher(craft, st);
        if (bestQ >= qGoal)
            return bestQ;

        // Exact mathematical upper bound on 1 pre-touch + GS + Inno + Byregot
        int remQ = qGoal - st.Quality;
        int maxPreMult = st.Condition == Condition.Excellent ? 48 : (st.Condition == Condition.Good ? 34 : 28);
        if (remQ > Math.Max(1, bq) * maxPreMult)
            return bestQ;

        bool TryPre(ReadOnlySpan<Skills> preSeq)
        {
            var cur = st;
            foreach (var a in preSeq)
            {
                if (!Simulator.CanUseAction(craft, cur, a) || Simulator.GetSuccessRate(cur, a) < 0.999)
                    return false;
                cur = DetStepSim(craft, cur, a);
                if (cur.Durability <= 0 || cur.Progress >= craft.CraftProgress)
                {
                    if (cur.Progress >= craft.CraftProgress && cur.Durability >= 0 && cur.Quality > bestQ)
                        bestQ = cur.Quality;
                    return bestQ >= qGoal;
                }
            }
            int q1 = CalcDetByregotFinisher(craft, cur);
            if (q1 > bestQ)
                bestQ = q1;
            return bestQ >= qGoal;
        }

        if (TryPre([Skills.PrudentTouch])) return bestQ;
        if (TryPre([Skills.PreparatoryTouch])) return bestQ;
        if (TryPre([Skills.PreciseTouch])) return bestQ;
        if (TryPre([Skills.TrainedFinesse])) return bestQ;
        if (st.PrevComboAction is Skills.StandardTouch or Skills.Observe)
        {
            if (TryPre([Skills.AdvancedTouch])) return bestQ;
        }
        if (st.PrevComboAction == Skills.BasicTouch)
        {
            if (TryPre([Skills.StandardTouch])) return bestQ;
            if (TryPre([Skills.RefinedTouch])) return bestQ;
        }
        if (TryPre([Skills.BasicTouch])) return bestQ;
        if (TryPre([Skills.DelicateSynthesis])) return bestQ;
        if (TryPre([Skills.Observe, Skills.AdvancedTouch])) return bestQ;
        if (st.TrainedPerfectionAvailable && !st.TrainedPerfectionActive)
        {
            if (TryPre([Skills.TrainedPerfection, Skills.PreparatoryTouch])) return bestQ;
        }
        if (st.InnovationLeft == 0)
        {
            if (TryPre([Skills.Innovation, Skills.PrudentTouch])) return bestQ;
            if (TryPre([Skills.Innovation, Skills.PreparatoryTouch])) return bestQ;
        }
        return bestQ;
    }

    private static StepState StepDeterministicNormal(CraftState craft, StepState s, Skills action, bool forceFail)
    {
        var (_, next) = Simulator.Execute(craft, s, action, forceFail ? 0.9999f : 0.0f, 0.9999f);
        next.Condition = Condition.Normal;
        return next;
    }
}
