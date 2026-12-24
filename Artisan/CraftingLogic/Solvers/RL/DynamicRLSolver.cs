using Artisan.RawInformation.Character;
using Artisan.Resources.RL;
using System.Collections.Generic;

namespace Artisan.CraftingLogic.Solvers.RL;

public class DynamicRLSolverDefinition : ISolverDefinition
{
    public const string EnglishName = "RL Solver";

    public IEnumerable<ISolverDefinition.Desc> Flavours(CraftState craft)
    {
        string unsupported = !RLModelInference.Instance.IsLoaded
            ? string.Format(RLStrings.UnsupportedNotLoaded, RLModelInference.Instance.LoadError)
            : craft.StatLevel < 80
                ? RLStrings.UnsupportedLevel
                : "";

        int autoPriority = P.Config.RLSolverConfig.PreferRLByDefault ? -10 : 1;

        yield return new(this, (int)RLSceneFlavor.Auto, autoPriority, RLStrings.SolverAuto, unsupported);
        yield return new(this, (int)RLSceneFlavor.StrictZeroFailMaxYield, 6, RLStrings.SolverSafe, unsupported);
        yield return new(this, (int)RLSceneFlavor.SpeedEfficiencyFirst, 7, RLStrings.SolverSpeed, unsupported);
    }

    public IEnumerable<ISolverDefinition.Desc> Flavours()
    {
        yield return new(this, (int)RLSceneFlavor.Auto, -10, RLStrings.SolverAuto);
        yield return new(this, (int)RLSceneFlavor.StrictZeroFailMaxYield, 6, RLStrings.SolverSafe);
        yield return new(this, (int)RLSceneFlavor.SpeedEfficiencyFirst, 7, RLStrings.SolverSpeed);
    }

    public Solver Create(CraftState craft, int flavour) => new DynamicRLSolver((RLSceneFlavor)flavour);
}

public class DynamicRLSolver : Solver
{
    private readonly RLSceneFlavor _flavor;
    private double _elapsedRealSec;
    private int _rawActionsUsed;
    private int _lastRecordedIndex;
    private Solver? _fallbackSolver;

    public DynamicRLSolver(RLSceneFlavor flavor = RLSceneFlavor.Auto)
    {
        _flavor = flavor;
    }

    public override Solver Clone()
    {
        var copy = (DynamicRLSolver)MemberwiseClone();
        copy._fallbackSolver = _fallbackSolver?.Clone();
        return copy;
    }

    public override Recommendation Solve(CraftState craft, StepState step)
    {
        if (step.Index <= 1 && step.PrevComboAction == Skills.None)
        {
            _elapsedRealSec = 0.0;
            _rawActionsUsed = 0;
            _lastRecordedIndex = 1;
        }
        else if (step.PrevComboAction != Skills.None && step.Index >= _lastRecordedIndex)
        {
            // If the player manually executed several actions before enabling Artisan, estimate elapsed time from step index for seamless mid-craft takeover
            if (_rawActionsUsed == 0 && step.Index > 1)
            {
                _rawActionsUsed = step.Index - 1;
                _elapsedRealSec = (step.Index - 1) * 2.25;
            }
            else
            {
                _rawActionsUsed += 1;
                _elapsedRealSec += RLModelInference.RealSecondsOf(step.PrevComboAction);
            }
            _lastRecordedIndex = step.Index;
        }

        // Fallback safely to built-in solvers if RL weights are not loaded
        if (!RLModelInference.Instance.IsLoaded)
        {
            _fallbackSolver ??= craft.CraftExpert ? new ExpertSolver() : new StandardSolver();
            return _fallbackSolver.Solve(craft, step);
        }

        var ctx = AutoSceneAnalyzer.Analyze(craft, _flavor);
        var (skill, prob, val, usedMc, mcScore) = RLModelInference.Instance.SelectAction(
            craft, step, ctx, _elapsedRealSec, _rawActionsUsed);

        if (Simulator.CannotUseAction(craft, step, skill, out _))
        {
            _fallbackSolver ??= craft.CraftExpert ? new ExpertSolver() : new StandardSolver();
            return _fallbackSolver.Solve(craft, step);
        }

        string modeLabel = _flavor switch
        {
            RLSceneFlavor.StrictZeroFailMaxYield => RLStrings.ModeSafe,
            RLSceneFlavor.SpeedEfficiencyFirst => RLStrings.ModeSpeed,
            _ => RLStrings.ModeAuto,
        };
        string badges = "";
        if (usedMc) badges += $" | {RLStrings.LookaheadActive}";
        if (ctx.UseSafetyShield) badges += $" | {RLStrings.ShieldActive}";
        string comment = $"RL ({modeLabel}){badges}";

        return new Recommendation(skill, comment);
    }
}
