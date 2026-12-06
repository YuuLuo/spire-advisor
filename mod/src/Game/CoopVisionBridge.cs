using System;
using System.Collections.Generic;
using System.Reflection;
using Godot;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Decisions;

namespace SpireAdvisor.Game;

/// <summary>
/// Zero-dependency reflection bridge to the optional CoopVision mod (v1.3.0+, Workshop 3848964413).
/// Reads CoopVision's live selected teammate, active tab, hover-peek target, panel visibility,
/// display name helper, and toggle hotkey without any compile-time reference to CoopVision.dll.
/// Purely read-only and exception-safe.
/// </summary>
public static class CoopVisionBridge
{
    private const BindingFlags AnyStatic = BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;
    private const BindingFlags AnyInstance = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;

    private static int _probeAttempts;
    private static bool _found;
    private static bool _loggedFound;

    private static FieldInfo? _overlayField;
    private static PropertyInfo? _rootLayerProp;
    private static FieldInfo? _configField;
    private static FieldInfo? _mainPanelField;
    private static FieldInfo? _selectedNetIdField;
    private static FieldInfo? _activeTabField;
    private static FieldInfo? _hoverPeekField;

    private static PropertyInfo? _hoverRootPanelProp;
    private static FieldInfo? _hoverNetIdField;

    private static PropertyInfo? _cfgToggleHotkeyProp;
    private static PropertyInfo? _cfgPanelVisibleProp;
    private static PropertyInfo? _cfgPanelCollapsedProp;

    private static MethodInfo? _getDisplayNameMethod;

    /// <summary>True if the CoopVision assembly is loaded in the current AppDomain.</summary>
    public static bool IsInstalled
    {
        get
        {
            EnsureProbed();
            return _found;
        }
    }

    /// <summary>CoopVision's configured toggle hotkey (defaults to "F10" if unavailable).</summary>
    public static string ToggleHotkey
    {
        get
        {
            try
            {
                EnsureProbed();
                if (!_found || _overlayField == null || _configField == null || _cfgToggleHotkeyProp == null)
                {
                    return "F10";
                }
                object? overlay = _overlayField.GetValue(null);
                if (overlay == null)
                {
                    return "F10";
                }
                object? cfg = _configField.GetValue(overlay);
                if (cfg != null && _cfgToggleHotkeyProp.GetValue(cfg) is string key && !string.IsNullOrWhiteSpace(key))
                {
                    return key.Trim();
                }
            }
            catch
            {
                // Never throw across mod boundaries.
            }
            return "F10";
        }
    }

    /// <summary>True when CoopVision's main panel is currently visible and expanded on screen.</summary>
    public static bool IsPanelVisible
    {
        get
        {
            try
            {
                EnsureProbed();
                if (!_found || _overlayField == null)
                {
                    return false;
                }
                object? overlay = _overlayField.GetValue(null);
                return overlay != null && IsPanelVisibleInternal(overlay);
            }
            catch
            {
                return false;
            }
        }
    }

    /// <summary>
    /// Returns the teammate currently being inspected in CoopVision (hover-peek takes precedence over the main panel).
    /// Returns false if CoopVision is not installed, not visible, or inspecting the local player / nobody.
    /// </summary>
    public static bool TryGetViewedTeammate(
        RunState run,
        Player localPlayer,
        out Player? teammate,
        out string tabName,
        out bool isHoverPeek)
    {
        teammate = null;
        tabName = "";
        isHoverPeek = false;
        try
        {
            if (run == null || localPlayer == null || run.Players.Count <= 1)
            {
                return false;
            }
            EnsureProbed();
            if (!_found || _overlayField == null)
            {
                return false;
            }
            object? overlay = _overlayField.GetValue(null);
            if (overlay == null)
            {
                return false;
            }

            // 1. Hover-peek popup (takes priority while hovering a teammate in the left player bar)
            if (_hoverPeekField != null && _hoverRootPanelProp != null && _hoverNetIdField != null)
            {
                object? hoverPeek = _hoverPeekField.GetValue(overlay);
                if (hoverPeek != null)
                {
                    Control? hoverRoot = _hoverRootPanelProp.GetValue(hoverPeek) as Control;
                    if (hoverRoot != null && GodotObject.IsInstanceValid(hoverRoot) && hoverRoot.Visible)
                    {
                        ulong hoverId = ToUlong(_hoverNetIdField.GetValue(hoverPeek));
                        if (hoverId != 0 && hoverId != localPlayer.NetId)
                        {
                            Player? match = FindPlayerByNetId(run, hoverId);
                            if (match != null)
                            {
                                teammate = match;
                                tabName = "Hover";
                                isHoverPeek = true;
                                return true;
                            }
                        }
                    }
                }
            }

            // 2. Expanded main panel selected teammate
            if (IsPanelVisibleInternal(overlay) && _selectedNetIdField != null)
            {
                ulong selectedId = ToUlong(_selectedNetIdField.GetValue(overlay));
                if (selectedId != 0 && selectedId != localPlayer.NetId)
                {
                    Player? match = FindPlayerByNetId(run, selectedId);
                    if (match != null)
                    {
                        object? tab = _activeTabField?.GetValue(overlay);
                        teammate = match;
                        tabName = tab?.ToString() ?? "";
                        isHoverPeek = false;
                        return true;
                    }
                }
            }
        }
        catch
        {
            teammate = null;
            tabName = "";
            isHoverPeek = false;
        }
        return false;
    }

    /// <summary>
    /// Formats a player's display name using CoopVision's Sts2ReflectionBridge when available,
    /// falling back to localized character name + slot index (e.g. "静默猎手 P2").
    /// </summary>
    public static string GetPlayerDisplayName(RunState run, Player player)
    {
        int slotIndex = 0;
        try
        {
            if (run != null && player != null)
            {
                IReadOnlyList<Player> players = run.Players;
                for (int i = 0; i < players.Count; i++)
                {
                    if (ReferenceEquals(players[i], player) || players[i].NetId == player.NetId)
                    {
                        slotIndex = i;
                        break;
                    }
                }
            }
            EnsureProbed();
            if (_found && _getDisplayNameMethod != null && player != null)
            {
                if (_getDisplayNameMethod.Invoke(null, new object[] { player, slotIndex }) is string name
                    && !string.IsNullOrWhiteSpace(name))
                {
                    return name.Trim();
                }
            }
        }
        catch
        {
            // Fall through to local fallback.
        }
        string charName = Labels.CharacterName(player?.Character?.Id.Entry);
        return $"{charName} P{slotIndex + 1}";
    }

    private static void EnsureProbed()
    {
        if (_found || _probeAttempts >= 2)
        {
            return;
        }
        _probeAttempts++;
        try
        {
            Assembly? cvAsm = null;
            Type? modEntryType = null;
            Assembly[] loaded = AppDomain.CurrentDomain.GetAssemblies();
            for (int i = 0; i < loaded.Length; i++)
            {
                Assembly asm = loaded[i];
                Type? t;
                try
                {
                    t = asm.GetType("CoopVision.ModEntry", throwOnError: false);
                }
                catch
                {
                    continue;
                }
                if (t != null)
                {
                    cvAsm = asm;
                    modEntryType = t;
                    break;
                }
            }
            if (cvAsm == null || modEntryType == null)
            {
                return;
            }

            _overlayField = modEntryType.GetField("_overlayInstance", AnyStatic);
            Type? overlayType = cvAsm.GetType("CoopVision.UI.CoopVisionOverlay", throwOnError: false) ?? _overlayField?.FieldType;
            if (overlayType != null)
            {
                _rootLayerProp = overlayType.GetProperty("RootLayer", AnyInstance);
                _configField = overlayType.GetField("_config", AnyInstance);
                _mainPanelField = overlayType.GetField("_mainPanel", AnyInstance);
                _selectedNetIdField = overlayType.GetField("_selectedPlayerNetId", AnyInstance);
                _activeTabField = overlayType.GetField("_activeTab", AnyInstance);
                _hoverPeekField = overlayType.GetField("_hoverPeek", AnyInstance);
            }

            Type? hoverType = cvAsm.GetType("CoopVision.UI.TeammateHoverPeek", throwOnError: false) ?? _hoverPeekField?.FieldType;
            if (hoverType != null)
            {
                _hoverRootPanelProp = hoverType.GetProperty("RootPanel", AnyInstance);
                _hoverNetIdField = hoverType.GetField("_currentNetId", AnyInstance);
            }

            Type? cfgType = cvAsm.GetType("CoopVision.Config.ModConfig", throwOnError: false) ?? _configField?.FieldType;
            if (cfgType != null)
            {
                _cfgToggleHotkeyProp = cfgType.GetProperty("ToggleHotkey", AnyInstance);
                _cfgPanelVisibleProp = cfgType.GetProperty("PanelVisible", AnyInstance);
                _cfgPanelCollapsedProp = cfgType.GetProperty("PanelCollapsed", AnyInstance);
            }

            Type? bridgeType = cvAsm.GetType("CoopVision.Core.Sts2ReflectionBridge", throwOnError: false);
            if (bridgeType != null)
            {
                _getDisplayNameMethod = bridgeType.GetMethod(
                    "GetPlayerDisplayName",
                    AnyStatic,
                    binder: null,
                    types: new[] { typeof(Player), typeof(int) },
                    modifiers: null);
            }

            _found = true;
            if (!_loggedFound)
            {
                _loggedFound = true;
                Log.Info($"CoopVisionBridge bound to {cvAsm.GetName().Name} v{cvAsm.GetName().Version}");
            }
        }
        catch
        {
            // Never throw if CoopVision internals differ.
        }
    }

    private static bool IsPanelVisibleInternal(object overlay)
    {
        if (_rootLayerProp == null || _mainPanelField == null)
        {
            return false;
        }
        CanvasLayer? layer = _rootLayerProp.GetValue(overlay) as CanvasLayer;
        if (layer == null || !GodotObject.IsInstanceValid(layer) || !layer.Visible)
        {
            return false;
        }
        Control? panel = _mainPanelField.GetValue(overlay) as Control;
        if (panel == null || !GodotObject.IsInstanceValid(panel) || !panel.Visible)
        {
            return false;
        }
        if (_configField != null)
        {
            object? cfg = _configField.GetValue(overlay);
            if (cfg != null)
            {
                if (_cfgPanelVisibleProp != null && _cfgPanelVisibleProp.GetValue(cfg) is bool visible && !visible)
                {
                    return false;
                }
            }
        }
        return true;
    }

    private static Player? FindPlayerByNetId(RunState run, ulong netId)
    {
        IReadOnlyList<Player> players = run.Players;
        for (int i = 0; i < players.Count; i++)
        {
            if (players[i].NetId == netId)
            {
                return players[i];
            }
        }
        return null;
    }

    private static ulong ToUlong(object? val)
    {
        if (val is ulong u)
        {
            return u;
        }
        if (val == null)
        {
            return 0;
        }
        try
        {
            return Convert.ToUInt64(val);
        }
        catch
        {
            return 0;
        }
    }
}
