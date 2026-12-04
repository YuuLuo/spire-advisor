using System.Reflection;
using System.Runtime.CompilerServices;
using MegaCrit.Sts2.Core.Entities.Players;
using SpireAdvisor.Decisions;
using SpireAdvisor.Game;
using SpireHost.Driver;
using SpireHost.Obs.Encoding;

var remap = typeof(Scanner).GetMethod("ApplyLocalSeat", BindingFlags.Static | BindingFlags.NonPublic);
if (remap == null)
{
    Console.Error.WriteLine("FAIL: Scanner does not map multiplayer decisions to the local seat");
    return 1;
}
foreach (int seat in new[] { 0, 2 })
{
    var decision = new Decision(DecisionKind.Map, null);
    decision.Add(Verb.Travel, 0);
    decision.Add(Verb.Proceed, 0);
    remap.Invoke(null, new object[] { decision, seat });
    decision.SealForTest();
    if (decision.ActingSeat != seat || decision.SeatMask != 1 << seat || decision.Actions.Exists(action => action.Seat != seat))
    {
        Console.Error.WriteLine($"FAIL: decision or action seat does not match local seat {seat}");
        return 1;
    }
}
Console.WriteLine("PASS: decisions and actions follow the local seat");

var localPlayer = (Player)RuntimeHelpers.GetUninitializedObject(typeof(Player));
var remotePlayer = (Player)RuntimeHelpers.GetUninitializedObject(typeof(Player));
var localTask = new TaskCompletionSource();
var remoteTask = new TaskCompletionSource();
var prompts = (List<SelectionPrompt>)typeof(SelectionCapture).GetField("_open", BindingFlags.Static | BindingFlags.NonPublic)!.GetValue(null)!;
var localPrompt = new SelectionPrompt { Player = localPlayer, Task = localTask.Task };
var remotePrompt = new SelectionPrompt { Player = remotePlayer, Task = remoteTask.Task };
prompts.Add(localPrompt);
prompts.Add(remotePrompt);
if (!ReferenceEquals(SelectionCapture.Top(localPlayer), localPrompt) || !ReferenceEquals(SelectionCapture.Top(remotePlayer), remotePrompt))
{
    Console.Error.WriteLine("FAIL: selection prompts were attributed to the wrong player");
    return 1;
}
localTask.SetResult();
if (SelectionCapture.Top(localPlayer) != null || !ReferenceEquals(SelectionCapture.Top(remotePlayer), remotePrompt))
{
    Console.Error.WriteLine("FAIL: completed prompts were not filtered correctly");
    return 1;
}
SelectionCapture.Clear();
Console.WriteLine("PASS: selection prompts are restricted to their player");

var options = EncoderOptions.FromResetFlags(795, 1, 2);
if (!options.SeesPrivate(2) || options.SeesPrivate(0) || options.SeesPrivate(1))
{
    Console.Error.WriteLine("FAIL: private cards are visible outside the selected seat");
    return 1;
}
Console.WriteLine("PASS: seat view hides other players' private cards");
return 0;
