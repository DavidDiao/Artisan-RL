using Artisan.RawInformation;
using ECommons;
using ECommons.DalamudServices;
using Lumina.Excel.Sheets;
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;

namespace Artisan.CraftingLogic.Solvers.RL;

public enum RLSceneFlavor
{
    Auto = 0,
    StrictZeroFailMaxYield = 2,
    SpeedEfficiencyFirst = 3,
}

internal readonly record struct RLSceneContext(
    bool IsCollectableMode,
    int TierQ1,
    int TierQ2,
    int TierQ3,
    float TierR1,
    float TierR2,
    float TierR3,
    float MaterialWeight,
    bool UseSafetyShield,
    bool AllowAbandon,
    int McRollouts,
    bool ReserveSteadyHandForFinalCraft = false
);

/// <summary>
/// Automatically classifies the economic profile and risk preference of the current recipe:
/// 1. Recursively inspects ingredients and sub-recipes for starred masterbooks, timed/folklore nodes,
///    HQ intermediates, and vendor/basic gatherable materials;
/// 2. Asynchronously queries Universalis market prices in the background (with heuristic fallback offline);
/// 3. Extracts exact 3-tier quality thresholds and relative payout ratios from game data sheets
///    (CollectablesShopItem / HWDCrafterSupply / SatisfactionSupply / Wachumeqimeqi / Cosmic Exploration).
/// </summary>
internal static class AutoSceneAnalyzer
{
    private sealed record RecipeStaticMeta(
        uint RecipeId,
        bool IsStarred,
        bool HasTimedGatherMat,
        bool HasSpecialCurrencyMat,
        bool AllVendorOrBasicGather,
        float PayoutR1,
        float PayoutR2,
        float PayoutR3,
        bool IsCosmicSingleSteadyPreCraft,
        bool IsCosmicStrictGold1080,
        IReadOnlyList<(uint ItemId, int Amount)> LeafMarketItems
    );

    private static readonly ConcurrentDictionary<uint, RecipeStaticMeta> StaticCache = new();
    private static readonly ConcurrentDictionary<uint, double> UnitPriceCache = new();
    private static readonly ConcurrentDictionary<uint, byte> FetchInFlight = new();

    public static RLSceneContext Analyze(CraftState craft, RLSceneFlavor flavor)
    {
        var cfg = P.Config.RLSolverConfig;
        bool isCollectable = craft.CraftCollectible || craft.CraftRequiredQuality > 0 || (craft.CraftExpert && !craft.CraftHQ);

        // 1. Three-tier quality thresholds (prefer Artisan's parsed game-sheet breakpoints; fallback to 55/75/95% regular or 52/76/100% expert)
        int maxQ = Math.Max(1, craft.CraftQualityMax);
        int q1 = craft.CraftQualityMin1;
        int q2 = craft.CraftQualityMin2;
        int q3 = craft.CraftQualityMin3;
        if (isCollectable)
        {
            if (q3 <= 0)
                q3 = craft.CraftExpert ? maxQ : Math.Max(1, (int)Math.Round(maxQ * 0.95));
            if (q2 <= 0)
                q2 = craft.CraftExpert ? Math.Max(1, (int)Math.Round(q3 * 0.76)) : Math.Max(1, (int)Math.Round(maxQ * 0.75));
            if (q1 <= 0)
                q1 = craft.CraftExpert ? Math.Max(1, (int)Math.Round(q3 * 0.52)) : Math.Max(1, (int)Math.Round(maxQ * 0.55));
            q1 = Math.Clamp(q1, 1, q3);
            q2 = Math.Clamp(q2, q1, q3);
        }
        else
        {
            q1 = Math.Max(1, (int)Math.Round(maxQ * 0.55));
            q2 = Math.Max(q1, (int)Math.Round(maxQ * 0.75));
            q3 = maxQ;
        }

        var meta = GetOrBuildStaticMeta(craft);
        float r1 = meta.PayoutR1;
        float r2 = meta.PayoutR2;
        float r3 = meta.PayoutR3;
        bool reserveSteady = meta.IsCosmicSingleSteadyPreCraft;
        if (meta.IsCosmicStrictGold1080 && isCollectable && q3 < maxQ)
        {
            // Cosmic Exploration strict gold-star missions (e.g. A333): 85% only earns Silver; 100% quality is required for Gold!
            q2 = Math.Max(q1, q3);
            q3 = maxQ;
        }

        // 2. Asynchronously estimate per-craft ingredient market cost without blocking
        double? totalMarketGil = TryGetCachedMaterialCost(craft.RecipeId, meta, cfg.QueryMarketPriceForExpert && craft.CraftExpert);
        bool hasHQPadded = craft.InitialQuality > 0;

        int mcRollouts = !cfg.EnableMonteCarloLookahead
            ? 0
            : Math.Clamp(cfg.MonteCarloRollouts, 0, 32);

        bool allowAbandon = cfg.AllowEarlyAbandonOnDoomedCraft;

        // Manual override or explicit solver flavour
        if (flavor == RLSceneFlavor.StrictZeroFailMaxYield)
        {
            return new RLSceneContext(
                isCollectable, q1, q2, q3, r1, r2, r3,
                MaterialWeight: 0.95f,
                UseSafetyShield: true,
                AllowAbandon: false,
                McRollouts: mcRollouts,
                ReserveSteadyHandForFinalCraft: reserveSteady);
        }

        if (flavor == RLSceneFlavor.SpeedEfficiencyFirst)
        {
            return new RLSceneContext(
                isCollectable, q1, q2, q3, r1, r2, r3,
                MaterialWeight: 0.18f,
                UseSafetyShield: !craft.CraftExpert && cfg.EnforceZeroFailOnRegular,
                AllowAbandon: allowAbandon,
                McRollouts: mcRollouts,
                ReserveSteadyHandForFinalCraft: reserveSteady);
        }

        if (!cfg.AutoSceneAdaptation)
        {
            bool shield = !craft.CraftExpert && cfg.EnforceZeroFailOnRegular;
            return new RLSceneContext(
                isCollectable, q1, q2, q3, r1, r2, r3,
                MaterialWeight: Math.Clamp(cfg.ManualMaterialWeight, 0f, 1f),
                UseSafetyShield: shield,
                AllowAbandon: allowAbandon,
                McRollouts: mcRollouts,
                ReserveSteadyHandForFinalCraft: reserveSteady);
        }

        // 3. Automatic scene classification
        if (craft.CraftExpert)
        {
            bool isExpensiveMarket = totalMarketGil.HasValue && totalMarketGil.Value >= cfg.ExpensiveMaterialThresholdGil;

            // Expert sub-case 1: timed mats / HQ intermediates / expensive market mats -> prioritize high tier
            if (meta.HasTimedGatherMat || hasHQPadded || isExpensiveMarket)
            {
                return new RLSceneContext(
                    isCollectable, q1, q2, q3, r1, r2, r3,
                    MaterialWeight: 0.80f,
                    UseSafetyShield: false,
                    AllowAbandon: allowAbandon,
                    McRollouts: mcRollouts);
            }

            // Expert sub-case 1.5: Cosmic strict gold-star / pre-craft missions -> boost quality weight and reserve single Steady Hand for final craft
            if (meta.IsCosmicStrictGold1080 || craft.CraftRequiredQuality > 0)
            {
                return new RLSceneContext(
                    isCollectable, q1, q2, q3, r1, r2, r3,
                    MaterialWeight: 0.85f,
                    UseSafetyShield: false,
                    AllowAbandon: allowAbandon,
                    McRollouts: mcRollouts,
                    ReserveSteadyHandForFinalCraft: reserveSteady);
            }

            // Expert sub-case 2: Cosmic / vendor / cheap basic gatherable mats -> prioritize time efficiency and early abandon on doomed states
            float wFast = (craft.IsCosmic || meta.AllVendorOrBasicGather) ? 0.22f : 0.32f;
            return new RLSceneContext(
                isCollectable, q1, q2, q3, r1, r2, r3,
                MaterialWeight: wFast,
                UseSafetyShield: false,
                AllowAbandon: allowAbandon,
                McRollouts: mcRollouts,
                ReserveSteadyHandForFinalCraft: reserveSteady);
        }

        // Regular sub-case 3: standard scrip / custom delivery / role quest collectables
        if (isCollectable)
        {
            float wScrip = (meta.HasTimedGatherMat || hasHQPadded) ? 0.65f : 0.18f;
            return new RLSceneContext(
                true, q1, q2, q3, r1, r2, r3,
                MaterialWeight: wScrip,
                UseSafetyShield: cfg.EnforceZeroFailOnRegular,
                AllowAbandon: allowAbandon,
                McRollouts: mcRollouts);
        }

        // Regular sub-case 4: starred masterbook / timed mats / HQ intermediates / tomestone mats -> enforce 100% shield & max HQ
        bool isPreciousRegular = meta.IsStarred || meta.HasTimedGatherMat || meta.HasSpecialCurrencyMat || hasHQPadded
            || (totalMarketGil.HasValue && totalMarketGil.Value >= cfg.ExpensiveMaterialThresholdGil);
        if (isPreciousRegular)
        {
            return new RLSceneContext(
                false, q1, q2, q3, r1, r2, r3,
                MaterialWeight: 0.92f,
                UseSafetyShield: true,
                AllowAbandon: false,
                McRollouts: mcRollouts);
        }

        // Regular sub-case 5: standard 0-star regular crafts (prioritize reliable HQ by default for self-use)
        return new RLSceneContext(
            false, q1, q2, q3, r1, r2, r3,
            MaterialWeight: 0.85f,
            UseSafetyShield: cfg.EnforceZeroFailOnRegular,
            AllowAbandon: false,
            McRollouts: mcRollouts);
    }

    private static RecipeStaticMeta GetOrBuildStaticMeta(CraftState craft)
    {
        if (craft.RecipeId != 0 && StaticCache.TryGetValue(craft.RecipeId, out var cached))
            return cached;

        bool isStarred = craft.LevelTable.Stars > 0;
        bool hasTimed = false;
        bool hasSpecial = false;
        bool allCheap = true;
        var leafCounts = new Dictionary<uint, int>();

        bool isCosmicSingleSteadyPre = false;
        bool isCosmicStrictGold1080 = false;
        try
        {
            if (craft.Recipe.RowId != 0)
            {
                var visited = new HashSet<uint>();
                ScanIngredientsRecursive(craft.Recipe, 1, 0, visited, leafCounts, ref hasTimed, ref hasSpecial, ref allCheap);

                if (craft.IsCosmic)
                {
                    var rid = craft.Recipe.RowId;
                    var missionRec = LuminaSheets.Sheet<WKSMissionRecipe>().FirstOrDefault(mr => mr.Recipe.Any(r => r.RowId == rid));
                    if (missionRec.RowId != 0)
                    {
                        var missionUnit = LuminaSheets.Sheet<WKSMissionUnit>().FirstOrDefault(mu => mu.WKSMissionRecipe.RowId == (ushort)missionRec.RowId);
                        if (missionUnit.RowId != 0)
                        {
                            if (missionUnit.GoldStarRequirement == 1080 && missionUnit.SilverStarRequirement >= 980)
                                isCosmicStrictGold1080 = true;
                            var missionToDo = LuminaSheets.Sheet<WKSMissionToDo>().GetRowOrDefault(missionUnit.MissionToDo[0].RowId);
                            if (missionToDo.HasValue && missionToDo.Value.TemporaryAction.RowId != 0 &&
                                missionRec.Recipe.Count > 1 && missionRec.Recipe[0].RowId == rid && missionRec.Recipe[1].RowId != 0)
                            {
                                isCosmicSingleSteadyPre = true;
                            }
                        }
                    }
                }
            }
        }
        catch (Exception ex)
        {
            Svc.Log.Debug($"[RLAutoScene] Ingredient tree scan fallback: {ex.Message}");
        }

        var (r1, r2, r3) = ExtractCollectablePayoutRatios(craft);
        var built = new RecipeStaticMeta(
            craft.RecipeId,
            isStarred,
            hasTimed,
            hasSpecial,
            allCheap,
            r1, r2, r3,
            isCosmicSingleSteadyPre,
            isCosmicStrictGold1080,
            leafCounts.Select(kv => (kv.Key, kv.Value)).ToList());

        if (craft.RecipeId != 0)
            StaticCache.TryAdd(craft.RecipeId, built);
        return built;
    }

    private static void ScanIngredientsRecursive(
        Recipe recipe,
        int multiplier,
        int depth,
        HashSet<uint> visitedRecipes,
        Dictionary<uint, int> leafMarketItems,
        ref bool hasTimed,
        ref bool hasSpecial,
        ref bool allVendorOrBasicGather)
    {
        if (depth > 3 || !visitedRecipes.Add(recipe.RowId))
            return;

        foreach (var ing in recipe.Ingredients())
        {
            uint itemId = ing.Item.RowId;
            if (itemId == 0 || ing.Amount <= 0)
                continue;

            int needed = Math.Max(1, ing.Amount * multiplier);

            // If this ingredient is a crafted intermediate with a sub-recipe, recursively scan for timed gatherable materials
            if (depth < 3 && LuminaSheets.RecipesByResultItem != null &&
                LuminaSheets.RecipesByResultItem[itemId].TryGetFirst(_ => true, out var subRecipe))
            {
                int yieldAmt = Math.Max(1, (int)subRecipe.AmountResult);
                int subBatches = (needed + yieldAmt - 1) / yieldAmt;
                ScanIngredientsRecursive(subRecipe, subBatches, depth + 1, visitedRecipes, leafMarketItems,
                    ref hasTimed, ref hasSpecial, ref allVendorOrBasicGather);
                continue;
            }

            // Base ingredient classification: NPC vendor vs gathering (normal vs timed/folklore nodes) vs special exchange items
            bool isVendor = Vendors.Sells(itemId);
            bool isGathered = false;
            bool isTimedNode = false;

            if (LuminaSheets.GatheringItemByItemId != null &&
                LuminaSheets.GatheringItemByItemId.TryGetValue(itemId, out uint gatherItemId))
            {
                isGathered = true;
                if (HiddenItems.Items.Any(h => h.ItemId == itemId))
                {
                    isTimedNode = true;
                }
                else if (LuminaSheets.GatheringPointBasesByGatheringItem != null && LuminaSheets.GatheringPointByBase != null)
                {
                    var transientSheet = LuminaSheets.Sheet<GatheringPointTransient>();
                    foreach (var pointBase in LuminaSheets.GatheringPointBasesByGatheringItem[gatherItemId])
                    {
                        if (LuminaSheets.GatheringPointByBase.TryGetValue(pointBase.RowId, out var gp))
                        {
                            if (transientSheet.TryGetRow(gp.RowId, out var trans) && trans.GatheringRarePopTimeTable.RowId > 0)
                            {
                                isTimedNode = true;
                                break;
                            }
                        }
                    }
                }
            }
            else if (LuminaSheets.FishingSpotItemIds != null && LuminaSheets.FishingSpotItemIds.Contains(itemId))
            {
                isGathered = true;
            }

            if (isTimedNode)
            {
                hasTimed = true;
                allVendorOrBasicGather = false;
            }
            else if (!isVendor && !isGathered)
            {
                // Neither vendor-sold nor basic gatherable (e.g. tomestone, scrip exchange, mob/extreme drops)
                hasSpecial = true;
                allVendorOrBasicGather = false;
            }

            if (!isVendor && LuminaSheets.ItemSheet != null &&
                LuminaSheets.ItemSheet.TryGetValue(itemId, out var itemRow) && !itemRow.IsUntradable)
            {
                leafMarketItems[itemId] = leafMarketItems.GetValueOrDefault(itemId) + needed;
            }
        }
    }

    private static (float R1, float R2, float R3) ExtractCollectablePayoutRatios(CraftState craft)
    {
        if (!craft.CraftCollectible && !craft.CraftExpert)
            return (0.83f, 0.92f, 1.00f);

        try
        {
            uint resultItemId = craft.ItemId != 0 ? craft.ItemId : craft.Recipe.ItemResult.RowId;
            if (resultItemId != 0)
            {
                // 1. Standard scrip collectables (CollectablesShopItem -> CollectablesShopRewardScrip: Low/Mid/High)
                var shopSheet = Svc.Data.GetSubrowExcelSheet<CollectablesShopItem>();
                if (shopSheet != null)
                {
                    foreach (var subrow in shopSheet.SelectMany(x => x))
                    {
                        if (subrow.Item.RowId == resultItemId && subrow.CollectablesShopRewardScrip.IsValid)
                        {
                            var rew = subrow.CollectablesShopRewardScrip.Value;
                            if (rew.HighReward > 0)
                            {
                                float r1 = Math.Clamp((float)rew.LowReward / rew.HighReward, 0.05f, 1.0f);
                                float r2 = Math.Clamp((float)rew.MidReward / rew.HighReward, r1, 1.0f);
                                return (r1, r2, 1.0f);
                            }
                        }
                    }
                }

                // 2. Ishgard Restoration (HWDCrafterSupply -> BaseReceive / MidReceive / HighReceive)
                if (craft.CollectableMetadataKey == 2 || craft.IshgardExpert)
                {
                    var hwdRow = GenericHelpers.FindRow<HWDCrafterSupply>(x => x.HWDCrafterSupplyParams.Any(y => y.ItemTradeIn.RowId == resultItemId));
                    if (hwdRow != null)
                    {
                        int idx = hwdRow.Value.HWDCrafterSupplyParams.IndexOf(x => x.ItemTradeIn.RowId == resultItemId);
                        if (idx >= 0)
                        {
                            var param = hwdRow.Value.HWDCrafterSupplyParams[idx];
                            if (TryExtractRewardTripletByReflection(param, out float hr1, out float hr2, out _))
                                return (hr1, hr2, 1.0f);
                        }
                    }
                    return craft.CraftExpert ? (0.18f, 0.42f, 1.00f) : (0.50f, 0.75f, 1.00f);
                }

                // 3. Custom Deliveries (SatisfactionSupply)
                if (craft.CollectableMetadataKey == 3)
                    return (0.70f, 0.85f, 1.00f);

                // 4. Studium / 7.x Wachumeqimeqi role deliveries
                if (craft.CollectableMetadataKey is 4 or 6)
                    return (0.65f, 0.82f, 1.00f);
            }
        }
        catch (Exception ex)
        {
            Svc.Log.Debug($"[RLAutoScene] Collectable payout lookup fallback: {ex.Message}");
        }

        // 5. Cosmic Exploration or generic expert collectables
        if (craft.IsCosmic || craft.CollectableMetadataKey == 7)
            return (0.25f, 0.60f, 1.00f);

        return craft.CraftExpert
            ? (0.30f, 0.65f, 1.00f)
            : (0.83f, 0.92f, 1.00f);
    }

    private static bool TryExtractRewardTripletByReflection(object paramStruct, out float r1, out float r2, out string rawDesc)
    {
        r1 = 0f;
        r2 = 0f;
        rawDesc = "";
        try
        {
            var t = paramStruct.GetType();
            var bProp = t.GetProperty("BaseReceive", BindingFlags.Public | BindingFlags.Instance);
            var mProp = t.GetProperty("MidReceive", BindingFlags.Public | BindingFlags.Instance);
            var hProp = t.GetProperty("HighReceive", BindingFlags.Public | BindingFlags.Instance);
            if (bProp != null && mProp != null && hProp != null)
            {
                float lo = ReadRewardAmount(bProp.GetValue(paramStruct));
                float mid = ReadRewardAmount(mProp.GetValue(paramStruct));
                float hi = ReadRewardAmount(hProp.GetValue(paramStruct));
                if (hi > 0f && lo >= 0f && mid >= lo)
                {
                    r1 = Math.Clamp(lo / hi, 0.05f, 1.0f);
                    r2 = Math.Clamp(mid / hi, r1, 1.0f);
                    rawDesc = $"{lo:F0}/{mid:F0}/{hi:F0}";
                    return true;
                }
            }
        }
        catch { }
        return false;
    }

    private static float ReadRewardAmount(object? rowRefOrVal)
    {
        if (rowRefOrVal == null) return 0f;
        if (rowRefOrVal is ushort us) return us;
        if (rowRefOrVal is uint ui) return ui;
        if (rowRefOrVal is int ii) return ii;
        var valProp = rowRefOrVal.GetType().GetProperty("Value");
        var inner = valProp != null ? valProp.GetValue(rowRefOrVal) : rowRefOrVal;
        if (inner == null) return 0f;
        foreach (var fieldName in new[] { "ScripRewardAmount", "Points", "Amount", "RewardAmount" })
        {
            var p = inner.GetType().GetProperty(fieldName, BindingFlags.Public | BindingFlags.Instance);
            if (p != null && Convert.ToSingle(p.GetValue(inner)) is float fv && fv > 0f)
                return fv;
        }
        return 0f;
    }

    private static double? TryGetCachedMaterialCost(uint recipeId, RecipeStaticMeta meta, bool triggerAsyncFetch)
    {
        if (meta.LeafMarketItems.Count == 0)
            return 0.0;

        bool allCached = true;
        double sum = 0.0;
        var missing = new List<ulong>();

        foreach (var (itemId, amt) in meta.LeafMarketItems)
        {
            if (UnitPriceCache.TryGetValue(itemId, out double unitPrice))
            {
                sum += unitPrice * amt;
            }
            else
            {
                allCached = false;
                missing.Add(itemId);
            }
        }

        if (allCached)
            return sum;

        if (triggerAsyncFetch && recipeId != 0 && missing.Count > 0 && FetchInFlight.TryAdd(recipeId, 1))
        {
            var worldId = Svc.ClientState.IsLoggedIn ? Svc.Objects.LocalPlayer?.CurrentWorld.RowId : null;
            Task.Run(() =>
            {
                try
                {
                    if (worldId is > 0 && P.UniversalsisClient != null)
                    {
                        P.UniversalsisClient.PlayerWorld = worldId;
                        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(5));
                        var bulk = P.UniversalsisClient.GetBulkData(missing, cts.Token);
                        foreach (var id in missing)
                        {
                            if (bulk.TryGetValue(id, out var mb))
                            {
                                double price = mb.MinimumPriceNQ ?? mb.CurrentAveragePriceNQ ?? mb.AveragePriceNQ ?? 0.0;
                                if (price > 0)
                                    UnitPriceCache[(uint)id] = price;
                            }
                        }
                    }
                }
                catch { }
                finally
                {
                    FetchInFlight.TryRemove(recipeId, out _);
                }
            });
        }

        return null;
    }
}
