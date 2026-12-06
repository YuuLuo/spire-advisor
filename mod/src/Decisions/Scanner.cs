using System;
using System.Collections.Generic;
using System.Linq;
using Godot;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Entities.Rewards;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.Capstones;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.GameOverScreen;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Game;
using SpireHost.Driver;
using SpireHost.Driver.Combat;

namespace SpireAdvisor.Decisions;

public enum AdvisorTargetMode
{
    Dual,
    SelfOnly,
    Teammate,
}

public enum ScanState
{
    /// <summary>No run, game over, main menu.</summary>
    NoRun,

    /// <summary>A run with more than one player (retained for compatibility; multiplayer runs are scanned normally).</summary>
    Multiplayer,

    /// <summary>The game is busy (animation, enemy turn, room change, an action executing): no decision point.</summary>
    Busy,

    /// <summary>A decision point the host would advance without asking the policy (one action, or a gold reward).</summary>
    Auto,

    /// <summary>A decision point the policy is asked at.</summary>
    Ask,
}

public sealed class ScanResult
{
    public ScanState State;
    public string Note = "";
    public Decision Decision = null!;

    /// <summary>Auto: the index of the action the host applies.</summary>
    public int AutoIndex = -1;

    public CardSelectBuilder? Selection;

    /// <summary>Auto: a click the real UI needs and the host does not have (it is not counted as a host auto step).</summary>
    public bool UiOnly;

    public bool IsMultiplayer;
    public int PlayerCount = 1;
    public Player? TargetPlayer;
    public bool IsTeammateView;
    public string TargetName = "";
    public bool CoopVisionLinked;
}

/// <summary>
/// Finds the decision point the real client is at and builds the host's Decision for it (single seat), in the host's
/// priority order (DRIVER-API.md 5.2): an open selection prompt first, then the map, the reward screen, the combat,
/// the room. The central rules of RunDriver.Ask are applied (frame extensions, abandon filter, canonical sort, auto
/// gold, auto single). Main thread only.
/// </summary>
public sealed class Scanner
{
    private readonly Decision _d = new Decision();
    private readonly MapContext _map = new MapContext();
    private readonly CombatContext _combat = new CombatContext();
    private readonly RewardContext _reward = new RewardContext();
    private readonly CardRewardContext _cardReward = new CardRewardContext();
    private readonly List<CardRewardAlternative> _exposed = new List<CardRewardAlternative>(4);
    private readonly ShopContext _shop = new ShopContext();
    private readonly RestContext _rest = new RestContext();
    private readonly TreasureContext _treasure = new TreasureContext();
    private readonly EventContext _event = new EventContext();
    private readonly CrystalContext _crystal = new CrystalContext();
    private readonly BundleContext _bundle = new BundleContext();
    private readonly ConfirmContext _confirm = new ConfirmContext();
    private readonly ScanResult _result = new ScanResult();
    private readonly SpireAdvisor.Advisor.FrameSource _frames;

    private CardSelectBuilder? _selection;
    private RunState? _run;

    public RunContext? Context { get; private set; }

    public readonly EpisodeCounters Counters = new EpisodeCounters();

    private sealed class TeammateScratch
    {
        public readonly Decision Decision = new Decision();
        public readonly MapContext Map = new MapContext();
        public readonly CombatContext Combat = new CombatContext();
        public readonly RewardContext Reward = new RewardContext();
        public readonly CardRewardContext CardReward = new CardRewardContext();
        public readonly List<CardRewardAlternative> Exposed = new List<CardRewardAlternative>(4);
        public readonly ShopContext Shop = new ShopContext();
        public readonly RestContext Rest = new RestContext();
        public readonly TreasureContext Treasure = new TreasureContext();
        public readonly EventContext Event = new EventContext();
        public readonly ScanResult Result;

        public TeammateScratch()
        {
            Result = new ScanResult { Decision = Decision };
        }
    }

    private readonly TeammateScratch _primaryMate = new TeammateScratch();
    private readonly TeammateScratch _compMate = new TeammateScratch();

    public AdvisorTargetMode TargetMode = AdvisorTargetMode.Dual;
    public ulong PinnedTeammateNetId;

    /// <summary>Changes whenever a new run is attached (the frame header's episode id).</summary>
    public int Episode { get; private set; }

    public Scanner(SpireAdvisor.Advisor.FrameSource frames)
    {
        _frames = frames;
        _result.Decision = _d;
    }

    public RunContext? EnsureRunContext()
    {
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (run == null)
        {
            return null;
        }
        if (!ReferenceEquals(run, _run))
        {
            _run = run;
            Context = new RunContext(run, Counters);
            Episode++;
            _selection = null;
            PinnedTeammateNetId = 0;
            if (TargetMode == AdvisorTargetMode.Teammate)
            {
                TargetMode = AdvisorTargetMode.Dual;
            }
            SelectionCapture.Clear();
            DrawKnowledgeTracker.ResetTransientState();
        }
        return Context;
    }

    public ScanResult Scan()
    {
        ScanResult r = _result;
        r.AutoIndex = -1;
        r.Selection = null;
        r.UiOnly = false;
        r.Note = "";
        r.IsMultiplayer = false;
        r.PlayerCount = 1;
        r.TargetPlayer = null;
        r.IsTeammateView = false;
        r.TargetName = "";
        r.CoopVisionLinked = false;
        RunManager rm = RunManager.Instance;
        RunState? run = rm.DebugOnlyGetState();
        if (run == null || NRun.Instance == null || run.Players.Count == 0)
        {
            if (run == null)
            {
                _run = null;
                Context = null;
            }
            else
            {
                EnsureRunContext();
            }
            r.State = ScanState.NoRun;
            return r;
        }
        EnsureRunContext();
        if (rm.HasRunEnded || NOverlayStack.Instance?.Peek() is NGameOverScreen)
        {
            r.State = ScanState.NoRun;
            r.Note = "game over";
            return r;
        }
        if (run.IsGameOver)
        {
            // Guard against transient HP==0 frames during Fairy in a Bottle / Lizard Tail revivals.
            r.State = ScanState.Busy;
            r.Note = "reviving";
            return r;
        }
        Player me = LocalContext.GetMe(run) ?? run.Players[0];
        bool isMp = run.Players.Count > 1;
        r.IsMultiplayer = isMp;
        r.PlayerCount = run.Players.Count;
        r.TargetPlayer = me;
        r.IsTeammateView = false;
        r.TargetName = isMp ? CoopVisionBridge.GetPlayerDisplayName(run, me) : "";
        r.CoopVisionLinked = false;
        r.State = ScanState.Busy;
        if (rm.IsChangingRooms || (NMapScreen.Instance?.IsTraveling ?? false))
        {
            r.Note = "room change";
            return r;
        }
        bool built;
        var openModal = NModalContainer.Instance?.OpenModal;
        if (openModal != null)
        {
            if (openModal is NAbandonRunConfirmPopup abandon
                && GodotObject.IsInstanceValid(abandon)
                && abandon._mainMenuNode == null
                && abandon._verticalPopup != null
                && GodotObject.IsInstanceValid(abandon._verticalPopup)
                && NCapstoneContainer.Instance?.InUse != true
                && !rm.IsPaused)
            {
                WinHistory.Fill(run, Counters);
                EventModel? activeEvent = run.CurrentRoom is EventRoom ? rm.EventSynchronizer.GetEventForPlayer(me) : null;
                _confirm.Key = ConfirmKeys.AbandonRun;
                _confirm.SourceModel = activeEvent;
                _d.Reset(DecisionKind.Confirm, null, actingSeat: 0, context: _confirm);
                _d.Add(Verb.ChooseOption, 0, GameRef.OfConfirm(false));
                _d.Add(Verb.ChooseOption, 0, GameRef.OfConfirm(true), flags: ActionFlags.Abandon);
                built = true;
            }
            else
            {
                r.Note = "popup";
                return r;
            }
        }
        else
        {
            if (NCapstoneContainer.Instance?.InUse == true || rm.IsPaused)
            {
                r.Note = "paused";
                return r;
            }
            WinHistory.Fill(run, Counters);
            if (!isMp || TargetMode != AdvisorTargetMode.Teammate)
            {
                // Single-player, Dual (primary = self, companion = teammate), or SelfOnly:
                // primary slot ALWAYS advises the local player and never hijacks local screens.
                built = BuildDecision(rm, run, me, r);
            }
            else
            {
                Player? pinned = FindTeammate(run, me, PinnedTeammateNetId);
                if (pinned != null)
                {
                    PinnedTeammateNetId = pinned.NetId;
                    r.TargetPlayer = pinned;
                    r.IsTeammateView = true;
                    r.CoopVisionLinked = false;
                    r.TargetName = CoopVisionBridge.GetPlayerDisplayName(run, pinned);
                    built = BuildTeammateDecision(rm, run, pinned, preferredTab: null, _d, _primaryMate, r);
                    if (!built && string.IsNullOrEmpty(r.Note))
                    {
                        r.Note = "teammate idle";
                    }
                }
                else
                {
                    built = BuildDecision(rm, run, me, r);
                }
            }
        }
        if (!built)
        {
            return r;
        }
        Decision d = _d;
        d.Episode = Context!;
        Player activeTarget = r.TargetPlayer ?? me;
        if (d.Kind is DecisionKind.Map or DecisionKind.Shop or DecisionKind.Rest or DecisionKind.Event or DecisionKind.Reward or DecisionKind.Treasure)
        {
            RoomDecisions.ExtendPotions(run, activeTarget, d);
        }
        d.Seal(allowAbandon: false);
        if (d.Actions.Count == 0)
        {
            r.Note = "no legal action";
            return r;
        }
        for (int i = 0; i < d.Actions.Count; i++)
        {
            if ((d.Actions[i].Flags & ActionFlags.AutoGold) != 0)
            {
                r.State = ScanState.Auto;
                r.AutoIndex = i;
                return r;
            }
        }
        if (d.Actions.Count == 1)
        {
            r.State = ScanState.Auto;
            r.AutoIndex = 0;
            r.UiOnly |= d.Kind == DecisionKind.CardSelect && _selection != null && _selection.UiConfirmOnly;
            r.Selection = d.Kind == DecisionKind.CardSelect ? _selection : null;
            return r;
        }
        r.State = ScanState.Ask;
        r.Selection = d.Kind == DecisionKind.CardSelect ? _selection : null;
        return r;
    }

    private static bool Quiet(RunManager rm, RunState run, Player player)
    {
        if (run.Players.Count == 1)
        {
            return !rm.ActionExecutor.IsRunning && rm.ActionExecutor.CurrentlyRunningAction == null && rm.ActionQueueSet.IsEmpty;
        }
        if (rm.ActionExecutor.IsRunning || rm.ActionExecutor.CurrentlyRunningAction != null)
        {
            return false;
        }
        var q = CombatReadiness.FindQueue(rm.ActionQueueSet, player.NetId);
        return q == null || q.actions.Count == 0;
    }

    private static Player? FindTeammate(RunState run, Player me, ulong preferredNetId)
    {
        IReadOnlyList<Player> players = run.Players;
        Player? fallback = null;
        for (int i = 0; i < players.Count; i++)
        {
            Player p = players[i];
            if (ReferenceEquals(p, me) || p.NetId == me.NetId)
            {
                continue;
            }
            if (preferredNetId != 0 && p.NetId == preferredNetId)
            {
                return p;
            }
            fallback ??= p;
        }
        return fallback;
    }

    private static bool HasMapVote(RunManager rm, Player player)
    {
        try
        {
            return rm.MapSelectionSynchronizer.GetVote(player) != null;
        }
        catch
        {
            return false;
        }
    }

    private static bool HasTreasureVote(RunManager rm, Player player)
    {
        try
        {
            var vote = rm.TreasureRoomRelicSynchronizer.GetPlayerVote(player);
            return vote != null && (vote.voteReceived || vote.index.HasValue);
        }
        catch
        {
            return false;
        }
    }

    private static bool HasSharedEventVote(RunManager rm, Player player)
    {
        try
        {
            return rm.EventSynchronizer.IsShared && rm.EventSynchronizer.GetPlayerVote(player) != null;
        }
        catch
        {
            return false;
        }
    }

    private static bool HasRestChoice(RunManager rm, RunState run, Player player)
    {
        try
        {
            if (rm.RestSiteSynchronizer.GetChosenOptionIndex(player.NetId) >= 0)
            {
                return true;
            }
            int successes = run.CurrentMapPointHistoryEntry?.GetEntry(player.NetId).RestSiteChoices.Count ?? 0;
            if (successes > 0)
            {
                IReadOnlyList<RestSiteOption> opts = rm.RestSiteSynchronizer.GetOptionsForPlayer(player);
                for (int i = 0; i < opts.Count; i++)
                {
                    if (opts[i].IsEnabled && opts[i] is not MendRestSiteOption)
                    {
                        return false;
                    }
                }
                return true;
            }
            return false;
        }
        catch
        {
            return false;
        }
    }

    private static NetScreenType SafeGetScreenType(RunManager rm, ulong netId)
    {
        try
        {
            return rm.InputSynchronizer.GetScreenType(netId);
        }
        catch
        {
            return NetScreenType.None;
        }
    }

    private bool BuildDecision(RunManager rm, RunState run, Player me, ScanResult r)
    {
        IOverlayScreen? top = NOverlayStack.Instance?.Peek();

        // P1: a selection prompt the game is waiting for (CARD_SELECT), or a nested selection screen.
        SelectionPrompt? prompt = SelectionCapture.Top(run.Players.Count > 1 ? me : null);
        if (prompt != null)
        {
            if (!ReferenceEquals(prompt.Player, me))
            {
                r.Note = "prompt of another player";
                return false;
            }
            IReadOnlyCollection<CardModel>? selected = OpenSelection(prompt, top);
            if (selected == null)
            {
                r.Note = "selection screen opening";
                return false;
            }
            if (prompt.Kind == CardSelectKind.ChooseACard && top is NChooseACardSelectionScreen choose)
            {
                ulong nowTicks = Time.GetTicksMsec();
                if (choose._screenComplete || choose._openedTicks == 0 || nowTicks < choose._openedTicks || nowTicks - choose._openedTicks <= 350)
                {
                    r.Note = "card select";
                    return false;
                }
            }
            if (_selection == null || !ReferenceEquals(_selection.Prompt, prompt))
            {
                _selection = new CardSelectBuilder(prompt, Context!, _frames.ClassProvider, 0);
            }
            _selection.Build(_d, selected, 0);
            return true;
        }
        _selection = null;
        switch (top)
        {
            case NCardRewardSelectionScreen crs:
                return CardRewardDecision(crs, top, r);
            case NChooseABundleSelectionScreen bs:
                RoomDecisions.Bundle(me, bs._bundles, bs._canSkip, _bundle, _d);
                return true;
            case NCrystalSphereScreen cs when cs._entity.DivinationCount > 0:
                if (!Quiet(rm, run, me))
                {
                    r.Note = "crystal sphere";
                    return false;
                }
                RoomDecisions.Crystal(cs._entity, _crystal, _d);
                return true;
        }

        // the map (it opens on top of a finished terminal reward screen)
        NMapScreen? map = NMapScreen.Instance;
        if (map != null && map.IsOpen && map.IsTravelEnabled)
        {
            if (run.Players.Count > 1 && HasMapVote(rm, me))
            {
                r.Note = "map voted";
                return false;
            }
            if (!Quiet(rm, run, me))
            {
                r.Note = "busy";
                return false;
            }
            return RoomDecisions.Map(run, _map, _d);
        }

        if (top is NRewardsScreen rw)
        {
            RewardsSet set = rw._rewardsSet;
            bool completed = rm.RewardsSetSynchronizer.IsRewardsSetCompleted(set);
            if ((completed && !rw._isTerminal) || !Quiet(rm, run, me))
            {
                r.Note = "rewards";
                return false;
            }
            _reward.Set = set;
            _reward.Terminal = rw._isTerminal;
            RoomDecisions.Reward(run, set, _reward, _d);
            return true;
        }

        // Unknown overlay screen (or finished Crystal Sphere still animating before Proceed enables):
        // do NOT fall through to P2/P3 behind the overlay.
        if (top is NCrystalSphereScreen csDone)
        {
            if (csDone._proceedButton == null || !GodotObject.IsInstanceValid(csDone._proceedButton) || !csDone._proceedButton.IsEnabled)
            {
                r.Note = "crystal sphere";
                return false;
            }
        }
        else if (top != null)
        {
            r.Note = "overlay";
            return false;
        }

        // P2: combat
        CombatManager cm = CombatManager.Instance;
        if (cm.IsInProgress)
        {
            NotReady why = CombatDecision.Enumerate(cm, rm, me, _combat, _d.Reset(DecisionKind.Combat, null, actingSeat: 0, context: _combat));
            if (why != NotReady.Ready)
            {
                r.Note = why.ToString();
                return false;
            }
            NPlayerHand? hand = NPlayerHand.Instance;
            if (hand != null && hand.IsInCardSelection)
            {
                r.Note = "hand selection";
                return false;
            }
            return true;
        }

        // P3: the room
        if (!Quiet(rm, run, me))
        {
            r.Note = "busy";
            return false;
        }
        NRun nrun = NRun.Instance!;
        NEventRoom? ev = nrun.EventRoom;
        if (ev != null && run.CurrentRoom is EventRoom)
        {
            if (run.Players.Count > 1 && HasSharedEventVote(rm, me))
            {
                r.Note = "event voted";
                return false;
            }
            EventModel? model = rm.EventSynchronizer.GetEventForPlayer(me);
            if (model == null)
            {
                r.Note = "event loading";
                return false;
            }
            if (rm.EventSynchronizer._pendingOptionTasks.Exists(t => !t.IsCompleted))
            {
                r.Note = "event option running";
                return false;
            }
            if (model is FakeMerchant fm && !fm.StartedFight)
            {
                RoomDecisions.FakeMerchantShop(fm, _shop, _d);
                return true;
            }
            if (ev.CustomEventNode == null && ev.Layout != null && !ev.Layout.OptionButtons.Any())
            {
                r.Note = "event loading";
                return false;
            }
            return RoomDecisions.Event(model, me, _event, _d);
        }
        NRestSiteRoom? rest = nrun.RestSiteRoom;
        if (rest != null && run.CurrentRoom is RestSiteRoom)
        {
            if (rest._roomExiting)
            {
                r.Note = "rest";
                return false;
            }
            if (run.Players.Count > 1 && HasRestChoice(rm, run, me))
            {
                r.Note = "rest done";
                return false;
            }
            List<NRestSiteButton> restButtons = Assist.FindAll<NRestSiteButton>(rest);
            if (restButtons.Exists(b => GodotObject.IsInstanceValid(b) && !b.IsQueuedForDeletion() && b._executingOption))
            {
                r.Note = "rest";
                return false;
            }
            if (!RoomDecisions.Rest(run, me, _rest, _d))
            {
                r.Note = "rest";
                return false;
            }
            bool anyEnabled = false;
            for (int i = 0; i < _d.Actions.Count; i++)
            {
                LegalAction act = _d.Actions[i];
                if (act.Verb == Verb.Proceed)
                {
                    if (rest.ProceedButton != null && GodotObject.IsInstanceValid(rest.ProceedButton) && rest.ProceedButton.IsEnabled)
                    {
                        anyEnabled = true;
                        break;
                    }
                }
                else if (act.Verb == Verb.ChooseOption)
                {
                    if (restButtons.Exists(b => GodotObject.IsInstanceValid(b) && !b.IsQueuedForDeletion() && b.IsEnabled && ReferenceEquals(b.Option, act.Source.RestOption)))
                    {
                        anyEnabled = true;
                        break;
                    }
                }
            }
            if (!anyEnabled)
            {
                r.Note = "rest";
                return false;
            }
            return true;
        }
        NMerchantRoom? merchant = nrun.MerchantRoom;
        if (merchant != null && run.CurrentRoom is MerchantRoom)
        {
            var inv = rm.MerchantSynchronizer.GetInventoryFor(me);
            if (inv == null)
            {
                r.Note = "busy";
                return false;
            }
            string? wait = RoomDecisions.Shop(me, run, inv, _shop, _d);
            if (wait != null)
            {
                r.Note = wait;
                return false;
            }
            return true;
        }
        NTreasureRoom? treasure = nrun.TreasureRoom;
        if (treasure != null && run.CurrentRoom is TreasureRoom troom)
        {
            return TreasureDecision(rm, run, me, treasure, troom, r);
        }
        r.Note = "no decision";
        return false;
    }

    /// <summary>
    /// Independent read-only teammate scan for simultaneous dual-player HUD display.
    /// Uses dedicated scratch state so the local player's active Decision / Selection / Highlights are never touched.
    /// </summary>
    public ScanResult ScanCompanion()
    {
        ScanResult r = _compMate.Result;
        r.AutoIndex = -1;
        r.Selection = null;
        r.UiOnly = false;
        r.Note = "";
        r.IsMultiplayer = false;
        r.PlayerCount = 1;
        r.TargetPlayer = null;
        r.IsTeammateView = true;
        r.TargetName = "";
        r.CoopVisionLinked = false;
        r.State = ScanState.NoRun;

        RunManager rm = RunManager.Instance;
        RunState? run = rm.DebugOnlyGetState();
        if (run == null || NRun.Instance == null || run.Players.Count <= 1 || Context == null)
        {
            return r;
        }
        if (rm.HasRunEnded || run.IsGameOver || NOverlayStack.Instance?.Peek() is NGameOverScreen)
        {
            r.Note = "game over";
            return r;
        }
        Player me = LocalContext.GetMe(run) ?? run.Players[0];
        Player? teammate = null;
        string? preferredTab = null;
        bool linked = false;

        if (CoopVisionBridge.TryGetViewedTeammate(run, me, out Player? viewed, out string tabName, out bool isHoverPeek)
            && viewed != null)
        {
            teammate = viewed;
            preferredTab = isHoverPeek ? null : tabName;
            linked = true;
        }
        else
        {
            teammate = FindTeammate(run, me, PinnedTeammateNetId);
        }
        if (teammate == null)
        {
            return r;
        }

        r.IsMultiplayer = true;
        r.PlayerCount = run.Players.Count;
        r.TargetPlayer = teammate;
        r.IsTeammateView = true;
        r.CoopVisionLinked = linked;
        r.TargetName = CoopVisionBridge.GetPlayerDisplayName(run, teammate);
        r.State = ScanState.Busy;

        if (rm.IsChangingRooms || (NMapScreen.Instance?.IsTraveling ?? false))
        {
            r.Note = "room change";
            return r;
        }
        if (NCapstoneContainer.Instance?.InUse == true || rm.IsPaused)
        {
            r.Note = "paused";
            return r;
        }

        Decision d = _compMate.Decision;
        bool built = BuildTeammateDecision(rm, run, teammate, preferredTab, d, _compMate, r);
        if (!built)
        {
            if (string.IsNullOrEmpty(r.Note))
            {
                r.Note = "teammate idle";
            }
            return r;
        }
        d.Episode = Context;
        if (d.Kind is DecisionKind.Map or DecisionKind.Shop or DecisionKind.Rest or DecisionKind.Event or DecisionKind.Reward or DecisionKind.Treasure)
        {
            RoomDecisions.ExtendPotions(run, teammate, d);
        }
        d.Seal(allowAbandon: false);
        if (d.Actions.Count == 0)
        {
            r.Note = "no legal action";
            return r;
        }
        for (int i = 0; i < d.Actions.Count; i++)
        {
            if ((d.Actions[i].Flags & ActionFlags.AutoGold) != 0)
            {
                r.State = ScanState.Auto;
                r.AutoIndex = i;
                return r;
            }
        }
        if (d.Actions.Count == 1)
        {
            r.State = ScanState.Auto;
            r.AutoIndex = 0;
            return r;
        }
        r.State = ScanState.Ask;
        return r;
    }

    private bool BuildTeammateDecision(RunManager rm, RunState run, Player teammate, string? preferredTab, Decision d, TeammateScratch scratch, ScanResult r)
    {
        try
        {
            NetScreenType screen = SafeGetScreenType(rm, teammate.NetId);

            // Respect the teammate's synchronized active screen first so we never show stale
            // underlying room options (e.g. RestSite Smith/Rest) while the teammate is already
            // inside a child CardSelection / Rewards / Map screen.
            if (screen == NetScreenType.CardSelection)
            {
                if (TryTeammateCardReward(rm, teammate, d, scratch)) return true;
                if (TryTeammateRestCardSelect(rm, run, teammate, d)) return true;
                r.Note = "teammate card select";
                return false;
            }
            if (screen == NetScreenType.Rewards)
            {
                if (TryTeammateCardReward(rm, teammate, d, scratch)) return true;
                if (TryTeammateRewardsScreen(rm, run, teammate, d, scratch)) return true;
                r.Note = "teammate rewards";
                return false;
            }
            if (screen == NetScreenType.Map)
            {
                NMapScreen? map = NMapScreen.Instance;
                if (map != null && map.IsTravelEnabled && !HasMapVote(rm, teammate) && RoomDecisions.Map(run, scratch.Map, d) && d.Actions.Count > 0)
                {
                    return true;
                }
                r.Note = HasMapVote(rm, teammate) ? "map voted" : "teammate idle";
                return false;
            }

            if (string.Equals(preferredTab, "Combat", StringComparison.OrdinalIgnoreCase))
            {
                if (TryTeammateCombat(rm, teammate, d, scratch)) return true;
                if (TryTeammateCardReward(rm, teammate, d, scratch)) return true;
                if (TryTeammateRewardsScreen(rm, run, teammate, d, scratch)) return true;
                if (TryTeammateRoom(rm, run, teammate, d, scratch)) return true;
            }
            else if (string.Equals(preferredTab, "Room", StringComparison.OrdinalIgnoreCase))
            {
                if (TryTeammateCardReward(rm, teammate, d, scratch)) return true;
                if (TryTeammateRoom(rm, run, teammate, d, scratch)) return true;
                if (TryTeammateRewardsScreen(rm, run, teammate, d, scratch)) return true;
                if (TryTeammateCombat(rm, teammate, d, scratch)) return true;
            }
            else
            {
                // Default / Rewards / Hover: populated CardReward is highest priority, then Reward screen, Combat, Room.
                if (TryTeammateCardReward(rm, teammate, d, scratch)) return true;
                if (TryTeammateRewardsScreen(rm, run, teammate, d, scratch)) return true;
                if (TryTeammateCombat(rm, teammate, d, scratch)) return true;
                if (TryTeammateRoom(rm, run, teammate, d, scratch)) return true;
            }
        }
        catch (Exception e)
        {
            Log.Warn("teammate scan skipped: " + e.Message);
        }
        r.Note = "teammate idle";
        return false;
    }

    /// <summary>
    /// When a teammate at a RestSite enters NetScreenType.CardSelection (e.g. clicking Smith/Upgrade),
    /// synthesize a read-only DeckUpgrade CardSelect decision from their public Deck if Smith is unambiguously active.
    /// </summary>
    private bool TryTeammateRestCardSelect(RunManager rm, RunState run, Player teammate, Decision d)
    {
        if (CombatManager.Instance.IsInProgress || run.CurrentRoom is not RestSiteRoom || Context == null)
        {
            return false;
        }
        IReadOnlyList<RestSiteOption> opts = rm.RestSiteSynchronizer.GetOptionsForPlayer(teammate);
        if (opts == null || opts.Count == 0)
        {
            return false;
        }
        int chosenIdx = -1;
        int hoveredIdx = -1;
        try { chosenIdx = rm.RestSiteSynchronizer.GetChosenOptionIndex(teammate.NetId) ?? -1; } catch { }
        try { hoveredIdx = rm.RestSiteSynchronizer.GetHoveredOptionIndex(teammate.NetId) ?? -1; } catch { }

        bool smithUnambiguous = false;
        if (chosenIdx >= 0 && chosenIdx < opts.Count && opts[chosenIdx] is SmithRestSiteOption)
        {
            smithUnambiguous = true;
        }
        else if (hoveredIdx >= 0 && hoveredIdx < opts.Count && opts[hoveredIdx] is SmithRestSiteOption)
        {
            smithUnambiguous = true;
        }
        else
        {
            bool hasSmith = false;
            bool hasOtherCardSelectRest = false;
            for (int i = 0; i < opts.Count; i++)
            {
                RestSiteOption o = opts[i];
                if (!o.IsEnabled)
                {
                    continue;
                }
                if (o is SmithRestSiteOption)
                {
                    hasSmith = true;
                }
                else if (o is not HealRestSiteOption
                    && o is not DigRestSiteOption
                    && o is not LiftRestSiteOption
                    && o is not MendRestSiteOption
                    && o is not HatchRestSiteOption)
                {
                    hasOtherCardSelectRest = true;
                }
            }
            smithUnambiguous = hasSmith && !hasOtherCardSelectRest;
        }
        if (!smithUnambiguous || !RoomDecisions.AnyDeckCard(teammate, upgradable: true))
        {
            return false;
        }
        CardSelectorPrefs prefs = new CardSelectorPrefs(CardSelectorPrefs.UpgradeSelectionPrompt, 1)
        {
            Cancelable = true,
        };
        SelectionPrompt synth = new SelectionPrompt
        {
            Serial = -1,
            Entry = CardSelectEntry.DeckForUpgrade,
            InnerEntry = CardSelectEntry.DeckForUpgrade,
            Kind = CardSelectKind.DeckUpgrade,
            Player = teammate,
            PileType = PileType.Deck,
            HasPrefs = true,
            Prefs = prefs,
            ExpectMin = 1,
            ExpectMax = 1,
        };
        CardSelectBuilder builder = new CardSelectBuilder(synth, Context, _frames.ClassProvider, 0);
        builder.Build(d, Array.Empty<CardModel>(), 0);
        return d.Actions.Count > 0;
    }

    private bool TryTeammateCardReward(RunManager rm, Player teammate, Decision d, TeammateScratch scratch)
    {
        RewardsSetSynchronizer.PlayerRewardState? state = rm.RewardsSetSynchronizer.GetRewardStateForPlayer(teammate);
        List<RewardsSetSynchronizer.RewardsSetState>? stack = state?.rewardsStack;
        if (stack == null || stack.Count == 0)
        {
            return false;
        }
        for (int s = stack.Count - 1; s >= 0; s--)
        {
            RewardsSet? set = stack[s]?.set;
            if (set == null || rm.RewardsSetSynchronizer.IsRewardsSetCompleted(set))
            {
                continue;
            }
            List<Reward> rewards = set.Rewards;
            for (int i = 0; i < rewards.Count; i++)
            {
                if (rewards[i] is CardReward cr
                    && !cr.SuccessfullySelected
                    && cr.IsPopulated
                    && cr._cards != null
                    && cr._cards.Count > 0)
                {
                    List<CardRewardAlternative> alts = new List<CardRewardAlternative>(4);
                    try
                    {
                        IReadOnlyList<CardRewardAlternative> generated = CardRewardAlternative.Generate(cr);
                        if (generated != null)
                        {
                            for (int a = 0; a < generated.Count; a++)
                            {
                                alts.Add(generated[a]);
                            }
                        }
                    }
                    catch
                    {
                        // Fall through to explicit Skip check below.
                    }
                    if (cr.CanSkip && !alts.Exists(x => string.Equals(x.OptionId, "Skip", StringComparison.OrdinalIgnoreCase)))
                    {
                        alts.Add(new CardRewardAlternative("Skip", PostAlternateCardRewardAction.EndSelectionAndDoNotCompleteReward));
                    }
                    RoomDecisions.CardReward(cr, cr._cards, alts, scratch.CardReward, scratch.Exposed, d);
                    return d.Actions.Count > 0;
                }
            }
        }
        return false;
    }

    private bool TryTeammateRewardsScreen(RunManager rm, RunState run, Player teammate, Decision d, TeammateScratch scratch)
    {
        RewardsSetSynchronizer.PlayerRewardState? state = rm.RewardsSetSynchronizer.GetRewardStateForPlayer(teammate);
        List<RewardsSetSynchronizer.RewardsSetState>? stack = state?.rewardsStack;
        if (stack == null || stack.Count == 0)
        {
            return false;
        }
        RewardsSet? set = stack[stack.Count - 1]?.set;
        if (set == null || rm.RewardsSetSynchronizer.IsRewardsSetCompleted(set))
        {
            return false;
        }
        bool anyUntaken = false;
        for (int i = 0; i < set.Rewards.Count; i++)
        {
            if (!set.Rewards[i].SuccessfullySelected)
            {
                anyUntaken = true;
                break;
            }
        }
        if (!anyUntaken)
        {
            return false;
        }
        scratch.Reward.Set = set;
        scratch.Reward.Terminal = true;
        RoomDecisions.Reward(run, set, scratch.Reward, d);
        return d.Actions.Count > 0;
    }

    private bool TryTeammateCombat(RunManager rm, Player teammate, Decision d, TeammateScratch scratch)
    {
        CombatManager cm = CombatManager.Instance;
        if (!cm.IsInProgress || !teammate.Creature.IsAlive || cm.IsPlayerReadyToEndTurn(teammate) || teammate.PlayerCombatState == null)
        {
            return false;
        }
        NotReady why = CombatDecision.Enumerate(
            cm,
            rm,
            teammate,
            scratch.Combat,
            d.Reset(DecisionKind.Combat, null, actingSeat: 0, context: scratch.Combat),
            isLocalSeat: false);
        return why == NotReady.Ready && d.Actions.Count > 0;
    }

    private bool TryTeammateRoom(RunManager rm, RunState run, Player teammate, Decision d, TeammateScratch scratch)
    {
        if (CombatManager.Instance.IsInProgress || !Quiet(rm, run, teammate))
        {
            return false;
        }
        switch (run.CurrentRoom)
        {
            case MerchantRoom:
            {
                var inv = rm.MerchantSynchronizer.GetInventoryFor(teammate);
                if (inv != null)
                {
                    string? wait = RoomDecisions.Shop(teammate, run, inv, scratch.Shop, d);
                    if (wait == null && d.Actions.Count > 0)
                    {
                        return true;
                    }
                }
                break;
            }
            case RestSiteRoom:
            {
                if (!HasRestChoice(rm, run, teammate) && RoomDecisions.Rest(run, teammate, scratch.Rest, d) && d.Actions.Count > 0)
                {
                    return true;
                }
                break;
            }
            case EventRoom:
            {
                if (!HasSharedEventVote(rm, teammate))
                {
                    EventModel? ev = rm.EventSynchronizer.GetEventForPlayer(teammate);
                    if (ev is FakeMerchant fm && !fm.StartedFight && fm.Inventory != null)
                    {
                        RoomDecisions.FakeMerchantShop(fm, scratch.Shop, d);
                        if (d.Actions.Count > 0)
                        {
                            return true;
                        }
                    }
                    else if (ev != null && !ev.IsFinished && RoomDecisions.Event(ev, teammate, scratch.Event, d) && d.Actions.Count > 0)
                    {
                        return true;
                    }
                }
                break;
            }
            case TreasureRoom troom:
            {
                IReadOnlyList<RelicModel>? relics = rm.TreasureRoomRelicSynchronizer.CurrentRelics;
                if (relics != null && relics.Count > 0 && !HasTreasureVote(rm, teammate))
                {
                    RoomDecisions.Treasure(troom, TreasurePhase.Relic, relics, false, scratch.Treasure, d, allowSkip: false);
                    if (d.Actions.Count > 0)
                    {
                        return true;
                    }
                }
                break;
            }
        }
        NMapScreen? map = NMapScreen.Instance;
        if (map != null && map.IsOpen && map.IsTravelEnabled && !HasMapVote(rm, teammate))
        {
            return RoomDecisions.Map(run, scratch.Map, d) && d.Actions.Count > 0;
        }
        return false;
    }

    private bool CardRewardDecision(NCardRewardSelectionScreen screen, IOverlayScreen top, ScanResult r)
    {
        if (screen._completionSource == null || screen._completionSource.Task.IsCompleted)
        {
            r.Note = "card reward";
            return false;
        }
        CardReward? reward = null;
        if (NOverlayStack.Instance!._overlays is { } overlays)
        {
            foreach (IOverlayScreen o in overlays)
            {
                if (o is NRewardsScreen rs)
                {
                    foreach (Reward x in rs._rewardsSet.Rewards)
                    {
                        if (x is CardReward cr && ReferenceEquals(cr._currentlyShownScreen, screen))
                        {
                            reward = cr;
                        }
                    }
                }
            }
        }
        if (reward == null)
        {
            r.Note = "card reward without its reward";
            return false;
        }
        RoomDecisions.CardReward(reward, screen._options, screen._extraOptions, _cardReward, _exposed, _d);
        return true;
    }

    private bool TreasureDecision(RunManager rm, RunState run, Player me, NTreasureRoom node, TreasureRoom room, ScanResult r)
    {
        bool allowSkip = run.Players.Count == 1;
        IReadOnlyList<RelicModel>? relics = rm.TreasureRoomRelicSynchronizer.CurrentRelics;
        if (node._isRelicCollectionOpen)
        {
            if (relics == null || relics.Count == 0)
            {
                r.Note = "relic picking";
                return false;
            }
            if (run.Players.Count > 1 && HasTreasureVote(rm, me))
            {
                r.Note = "treasure voted";
                return false;
            }
            RoomDecisions.Treasure(room, TreasurePhase.Relic, relics, false, _treasure, _d, allowSkip: allowSkip);
            return true;
        }
        if (node._proceedButtonState == NTreasureRoom.ProceedButtonState.Proceed)
        {
            RoomDecisions.Treasure(room, TreasurePhase.Relic, Array.Empty<RelicModel>(), true, _treasure, _d, allowSkip: allowSkip);
            return true;
        }
        if (node._chestButton.IsEnabled)
        {
            RoomDecisions.Treasure(room, TreasurePhase.Chest, Array.Empty<RelicModel>(), false, _treasure, _d, allowSkip: allowSkip);
            return true;
        }
        r.Note = "chest opening";
        return false;
    }

    /// <summary>
    /// The current selection of the screen that shows this prompt, or null while that screen is not open yet
    /// (hand prompts: NPlayerHand in selection mode; the others: their overlay on top of the stack).
    /// </summary>
    private static IReadOnlyCollection<CardModel>? OpenSelection(SelectionPrompt p, IOverlayScreen? top)
    {
        switch (p.Kind)
        {
            case CardSelectKind.Hand:
            case CardSelectKind.HandDiscard:
            case CardSelectKind.HandUpgrade:
            {
                NPlayerHand? hand = NPlayerHand.Instance;
                return hand != null && hand.IsInCardSelection ? hand._selectedCards : null;
            }
            case CardSelectKind.ChooseACard:
                return top is NChooseACardSelectionScreen ? Array.Empty<CardModel>() : null;
            default:
                return top switch
                {
                    NSimpleCardSelectScreen s => s._selectedCards,
                    NCombatPileCardSelectScreen s => s._selectedCards,
                    NDeckUpgradeSelectScreen s => s._selectedCards,
                    NDeckTransformSelectScreen s => s._selectedCards,
                    NDeckEnchantSelectScreen s => s._selectedCards,
                    NDeckCardSelectScreen s => s._selectedCards,
                    _ => null,
                };
        }
    }
}
