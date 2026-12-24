using Artisan.Resources.RL;
using Artisan.UI;
using Dalamud.Bindings.ImGui;
using Dalamud.Interface.Components;
using System;

namespace Artisan.CraftingLogic.Solvers.RL;

[Serializable]
public class RLSolverSettings
{
    /// <summary>Prefer the RL solver by default for eligible recipes.</summary>
    public bool PreferRLByDefault = true;

    /// <summary>Automatically adapt strategy weights based on recipe stars, timed/folklore mats, HQ intermediates, collectable payout slope, and market prices.</summary>
    public bool AutoSceneAdaptation = true;

    /// <summary>Enforce a deterministic completion safety shield on regular and high-value recipes.</summary>
    public bool EnforceZeroFailOnRegular = true;

    /// <summary>Allow early Abandon Craft on doomed or unrecoverable expert states to save crafting time.</summary>
    public bool AllowEarlyAbandonOnDoomedCraft = true;

    /// <summary>Enable Monte Carlo endgame lookahead when top candidate actions are close.</summary>
    public bool EnableMonteCarloLookahead = true;

    /// <summary>Number of paired CRN full-terminal rollouts per candidate action (default 16; Expert recipes automatically use 2x streams).</summary>
    public int MonteCarloRollouts = 16;

    /// <summary>Asynchronously query Universalis ingredient prices on expert recipes to distinguish cheap speed-crafts from expensive high-value crafts.</summary>
    public bool QueryMarketPriceForExpert = true;

    /// <summary>Total ingredient market value threshold (in Gil) above which a recipe is treated as high-value (default 15,000 Gil).</summary>
    public int ExpensiveMaterialThresholdGil = 15000;

    /// <summary>Manual material value weight when AutoSceneAdaptation is disabled (0.0 = max time efficiency, 1.0 = max quality/HQ priority).</summary>
    public float ManualMaterialWeight = 0.50f;

    public bool Draw()
    {
        bool changed = false;
        ImGui.Indent();

        changed |= Widgets.ToggleSwitchLabeled(RLStrings.PreferRLByDefault, ref PreferRLByDefault);
        ImGuiComponents.HelpMarker(RLStrings.PreferRLByDefaultHelp);

        changed |= Widgets.ToggleSwitchLabeled(RLStrings.AutoSceneAdaptation, ref AutoSceneAdaptation);
        ImGuiComponents.HelpMarker(RLStrings.AutoSceneAdaptationHelp);

        changed |= Widgets.ToggleSwitchLabeled(RLStrings.EnforceZeroFailOnRegular, ref EnforceZeroFailOnRegular);
        ImGuiComponents.HelpMarker(RLStrings.EnforceZeroFailOnRegularHelp);

        changed |= Widgets.ToggleSwitchLabeled(RLStrings.AllowEarlyAbandon, ref AllowEarlyAbandonOnDoomedCraft);
        ImGuiComponents.HelpMarker(RLStrings.AllowEarlyAbandonHelp);

        changed |= Widgets.ToggleSwitchLabeled(RLStrings.EnableLookahead, ref EnableMonteCarloLookahead);
        ImGuiComponents.HelpMarker(RLStrings.EnableLookaheadHelp);

        if (EnableMonteCarloLookahead)
        {
            ImGui.PushItemWidth(250);
            changed |= ImGui.SliderInt($"{RLStrings.LookaheadRollouts}###RLMCRollouts", ref MonteCarloRollouts, 4, 32);
            ImGui.PopItemWidth();
            ImGuiComponents.HelpMarker(RLStrings.LookaheadRolloutsHelp);
        }

        if (AutoSceneAdaptation)
        {
            changed |= Widgets.ToggleSwitchLabeled(RLStrings.QueryMarketPrice, ref QueryMarketPriceForExpert);
            ImGuiComponents.HelpMarker(RLStrings.QueryMarketPriceHelp);

            if (QueryMarketPriceForExpert)
            {
                ImGui.PushItemWidth(250);
                changed |= ImGui.SliderInt($"{RLStrings.ExpensiveThreshold}###RLExpMatGil", ref ExpensiveMaterialThresholdGil, 3000, 80000);
                ImGui.PopItemWidth();
                ImGuiComponents.HelpMarker(RLStrings.ExpensiveThresholdHelp);
            }
        }
        else
        {
            ImGui.PushItemWidth(250);
            changed |= ImGui.SliderFloat($"{RLStrings.ManualWeight}###RLManMatW", ref ManualMaterialWeight, 0.0f, 1.0f, "%.2f");
            ImGui.PopItemWidth();
            ImGuiComponents.HelpMarker(RLStrings.ManualWeightHelp);
        }

        var statusText = RLModelInference.Instance.IsLoaded
            ? RLStrings.ModelStatusReady
            : string.Format(RLStrings.ModelStatusError, RLModelInference.Instance.LoadError);
        ImGui.Spacing();
        ImGui.TextDisabled(statusText);

        ImGui.Unindent();
        ImGui.Dummy(new System.Numerics.Vector2(0, 8f));
        return changed;
    }
}
