using System;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;

namespace SpireHost.Driver;

// The members of the host's RunContext / EpisodeCounters that the encoder (HostSrc, unmodified) reads, implemented for
// the real client, using each player's public screen and votes for multiplayer observations.

/// <summary>Public win history (obs O3, GLOBAL 44-48): the host counts CombatManager.CombatWon; see SpireAdvisor.Game.WinHistory.</summary>
public sealed class EpisodeCounters
{
    public long CombatsWon;
    public int ElitesWon;
    public int BossesWon;
    public int LastWonRoomType = -1;
    public int LastWonTotalFloor = -1;
}

public sealed class RunContext
{
    public RunContext(RunState run, EpisodeCounters counters)
    {
        Run = run;
        Counters = counters;
    }

    public RunState Run { get; }

    public RunManager RunManager => RunManager.Instance;

    public EpisodeCounters Counters { get; }

    /// <summary>Public draw-pile position knowledge maintained by read-only Harmony hooks (DrawKnowledgeTracker).</summary>
    public DrawPileKnowledge DrawKnowledge { get; } = new DrawPileKnowledge();

    public bool IntentPerformed(Creature enemy) => SpireAdvisor.Game.IntentTracker.IntentPerformed(enemy);

    /// <summary>Single seat: the local potion popup's view (RunContext.IsPotionQueued without a multi-seat run).</summary>
    public bool IsPotionQueued(PotionModel potion) => potion.IsQueued;

    public DecisionKind SeatScreen(int seat)
    {
        NetScreenType screen = RunManager.InputSynchronizer.GetScreenType(Run.Players[seat].NetId);
        if (screen == NetScreenType.Map)
        {
            return DecisionKind.Map;
        }
        if (screen == NetScreenType.Rewards)
        {
            return DecisionKind.Reward;
        }
        if (CombatManager.Instance.IsInProgress)
        {
            return DecisionKind.Combat;
        }
        return Run.CurrentRoom switch
        {
            EventRoom => DecisionKind.Event,
            MerchantRoom => DecisionKind.Shop,
            RestSiteRoom => DecisionKind.Rest,
            TreasureRoom => DecisionKind.Treasure,
            MapRoom => DecisionKind.Map,
            _ => DecisionKind.None,
        };
    }

    public int SeatStatusBits(int seat)
    {
        var player = Run.Players[seat];
        int status = 0;
        if (RunManager.InputSynchronizer.GetScreenType(player.NetId) == NetScreenType.Map)
        {
            status |= (int)SeatStatus.Proceeded;
        }
        if (RunManager.MapSelectionSynchronizer._votes.Count > seat)
        {
            var vote = RunManager.MapSelectionSynchronizer.GetVote(player);
            if (vote.HasValue && vote.Value.mapGenerationCount == RunManager.MapSelectionSynchronizer.MapGenerationCount)
            {
                status |= (int)SeatStatus.VotedMap;
            }
        }
        if (RunManager.ActChangeSynchronizer._readyPlayers.Count > seat && RunManager.ActChangeSynchronizer._readyPlayers[seat])
        {
            status |= (int)SeatStatus.ActReady;
        }
        if (Run.CurrentRoom is EventRoom && RunManager.EventSynchronizer.IsShared
            && RunManager.EventSynchronizer._playerVotes.Count > seat
            && RunManager.EventSynchronizer.GetPlayerVote(player) != null)
        {
            status |= (int)SeatStatus.VotedSharedPage;
        }
        if (Run.CurrentRoom is TreasureRoom && RunManager.TreasureRoomRelicSynchronizer._votes.Count > seat
            && RunManager.TreasureRoomRelicSynchronizer.GetPlayerVote(player).voteReceived)
        {
            status |= (int)SeatStatus.VotedTreasure;
        }
        if (Run.CurrentRoom is RestSiteRoom && (Run.CurrentMapPointHistoryEntry?.GetEntry(player.NetId).RestSiteChoices.Count ?? 0) > 0)
        {
            status |= (int)SeatStatus.RestDone;
        }
        return status;
    }
}
