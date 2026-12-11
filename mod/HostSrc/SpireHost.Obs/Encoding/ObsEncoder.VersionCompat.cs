using System;
using System.Collections.Generic;
using System.Reflection;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Models.Relics;

namespace SpireHost.Obs.Encoding;

/// <summary>
/// Runtime version-compatibility shims allowing the same managed assembly to run cleanly
/// against both Slay the Spire 2 v0.114.0 and v0.115.0+:
///   - MelodyCmd.PlayedThisTurn / PlayedChoThisTurn / PlayedKiThisTurn (v0.114.0)
///     -> MelodyCmd.HasMelody / HasChoMelody / HasKiMelody (v0.115.0+)
///   - YahPower.Data.triggeredThisTurn (v0.114.0)
///     -> removed in v0.115.0+ (YahPower is no longer once-per-turn, so always armed)
///   - ConductorsBaton._triggeredThisTurn (v0.114.0)
///     -> ConductorsBaton._triggeredCompletions + MelodyCmd.Walk(owner, null).Resets (v0.115.0+)
/// </summary>
public sealed partial class ObsEncoder
{
    private const BindingFlags AnyStatic = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static;
    private const BindingFlags AnyInstance = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance;

    private static readonly Func<Player, CardTag, bool>? s_melodyHas = ResolveMelodyTagPredicate();
    private static readonly Func<Player, bool>? s_melodyHasCho = ResolveMelodySinglePredicate("HasChoMelody", "PlayedChoThisTurn");
    private static readonly Func<Player, bool>? s_melodyHasKi = ResolveMelodySinglePredicate("HasKiMelody", "PlayedKiThisTurn");

    private static readonly MethodInfo? s_yahGetInternalData;
    private static readonly FieldInfo? s_yahTriggeredThisTurnField;

    private static readonly FieldInfo? s_batonTriggeredThisTurnField =
        typeof(ConductorsBaton).GetField("_triggeredThisTurn", AnyInstance);
    private static readonly FieldInfo? s_batonTriggeredCompletionsField =
        typeof(ConductorsBaton).GetField("_triggeredCompletions", AnyInstance);
    private static readonly MethodInfo? s_melodyWalkMethod =
        typeof(MelodyCmd).GetMethod("Walk", AnyStatic, binder: null, new[] { typeof(Player), typeof(CardPlay) }, modifiers: null);
    private static readonly PropertyInfo? s_melodyWalkResetsProp =
        s_melodyWalkMethod?.ReturnType.GetProperty("Resets", AnyInstance);

    static ObsEncoder()
    {
        Type? yahDataType = typeof(YahPower).GetNestedType("Data", BindingFlags.Public | BindingFlags.NonPublic);
        if (yahDataType != null)
        {
            FieldInfo? trigField = yahDataType.GetField("triggeredThisTurn", AnyInstance);
            MethodInfo? getInternalOpen = typeof(PowerModel).GetMethod("GetInternalData", AnyInstance, binder: null, Type.EmptyTypes, modifiers: null);
            if (trigField != null && getInternalOpen != null && getInternalOpen.IsGenericMethodDefinition)
            {
                s_yahGetInternalData = getInternalOpen.MakeGenericMethod(yahDataType);
                s_yahTriggeredThisTurnField = trigField;
            }
        }
    }

    private static Func<Player, CardTag, bool>? ResolveMelodyTagPredicate()
    {
        Type[] sig = { typeof(Player), typeof(CardTag) };
        MethodInfo? m =
            typeof(MelodyCmd).GetMethod("HasMelody", AnyStatic, binder: null, sig, modifiers: null)
            ?? typeof(MelodyCmd).GetMethod("PlayedThisTurn", AnyStatic, binder: null, sig, modifiers: null);
        return m != null ? (Func<Player, CardTag, bool>)m.CreateDelegate(typeof(Func<Player, CardTag, bool>)) : null;
    }

    private static Func<Player, bool>? ResolveMelodySinglePredicate(string v115Name, string v114Name)
    {
        Type[] sig = { typeof(Player) };
        MethodInfo? m =
            typeof(MelodyCmd).GetMethod(v115Name, AnyStatic, binder: null, sig, modifiers: null)
            ?? typeof(MelodyCmd).GetMethod(v114Name, AnyStatic, binder: null, sig, modifiers: null);
        return m != null ? (Func<Player, bool>)m.CreateDelegate(typeof(Func<Player, bool>)) : null;
    }

    private static bool MelodyHas(Player player, CardTag tag) =>
        s_melodyHas != null && s_melodyHas(player, tag);

    private static bool MelodyHasCho(Player player) =>
        s_melodyHasCho != null ? s_melodyHasCho(player) : MelodyHas(player, CardTag.Cho);

    private static bool MelodyHasKi(Player player) =>
        s_melodyHasKi != null ? s_melodyHasKi(player) : MelodyHas(player, CardTag.Ki);

    private static bool IsYahPowerTriggeredThisTurn(YahPower yah)
    {
        // v0.115.0+ removed YahPower.Data (Yah no longer has a once-per-turn cap).
        if (s_yahGetInternalData == null || s_yahTriggeredThisTurnField == null)
        {
            return false;
        }
        object? data = s_yahGetInternalData.Invoke(yah, null);
        return data != null && (bool)s_yahTriggeredThisTurnField.GetValue(data)!;
    }

    private static bool IsConductorsBatonArmed(ConductorsBaton cb)
    {
        // v0.114.0 path
        if (s_batonTriggeredThisTurnField != null)
        {
            return !(bool)s_batonTriggeredThisTurnField.GetValue(cb)!;
        }
        // v0.115.0+ path: _triggeredCompletions holds reset-epoch indices already triggered this turn
        if (s_batonTriggeredCompletionsField != null)
        {
            if (s_batonTriggeredCompletionsField.GetValue(cb) is not HashSet<int> completions || completions.Count == 0)
            {
                return true;
            }
            Player? owner = cb.Owner;
            if (owner == null || s_melodyWalkMethod == null || s_melodyWalkResetsProp == null)
            {
                return false;
            }
            object? walk = s_melodyWalkMethod.Invoke(null, new object?[] { owner, null });
            int resets = walk != null ? (int)s_melodyWalkResetsProp.GetValue(walk)! : 0;
            return !completions.Contains(resets);
        }
        return false;
    }
}
