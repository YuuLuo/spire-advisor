using SpireAdvisor;
using SpireAdvisor.Ui;
using static SpireAdvisor.Ui.TapResult;

int checks = 0;
void Check(bool ok, string name)
{
    if (!ok) throw new Exception(name);
    checks++;
}

TapGesture g = new();
TapResult Tap(long time, float x = 0, float y = 0)
{
    g.OnPointerDown(x, y, time);
    return g.OnPointerUp(x, y, time + 10).Result;
}

Check(Tap(0) == None && g.Tick(259) == None, "single tap waits the full window");
Check(g.Tick(260) == SingleTap && g.Tick(300) == None, "single tap fires once at deadline");
Check(Tap(400) == None && Tap(500, 24, 20) == DoubleTap && g.Tick(1000) == None, "near double tap cancels single");
g.OnPointerDown(20, 20, 1100);
Check(g.OnPointerMove(31, 30, 1110).Result == None, "jitter under Euclidean threshold");
Check(g.OnPointerUp(31, 30, 1120).Result == None && g.Tick(1370) == SingleTap, "jitter still taps");
Check(Tap(1400) == None, "first tap pending");
g.OnPointerDown(0, 0, 1500);
Check(g.OnPointerMove(0, 16, 1510) == new TapUpdate(Dragging, 0, 16), "inclusive threshold and absolute delta");
Check(g.OnPointerMove(1, 1, 1520).Result == Dragging, "drag remains active if it comes back");
Check(g.OnPointerUp(5, 2, 1530) == new TapUpdate(DragEnded, 5, 2) && g.Tick(1800) == None, "drag cancels pending tap");
g.OnPointerDown(0, 0, 1810);
Check(g.OnPointerUp(20, 0, 1820).Result == DragEnded, "release-only movement is not a tap");
Check(Tap(1900) == None && Tap(2000, 24, 24) == None, "far tap does not double");
Check(g.Tick(2160) == SingleTap && g.Tick(2259) == None && g.Tick(2260) == SingleTap, "far singles keep independent deadlines");
Check(Tap(2300) == None && Tap(2400) == DoubleTap && Tap(2500) == None && g.Tick(2760) == SingleTap, "triple = double then single");
Tap(2800);
g.OnPointerDown(0, 0, 3025);
Check(g.Tick(3070) == None, "no single while pressed");
Check(g.OnPointerUp(0, 0, 3071).Result == None && g.Tick(3071) == SingleTap && g.Tick(3321) == SingleTap, "late release does not double");
Tap(3400);
g.OnPointerDown(0, 0, 3450);
g.Reset();
Check(!g.Pressed && g.OnPointerUp(0, 0, 3460).Result == None && g.Tick(4000) == None, "reset drops press and pending tap");
Check(Tap(4100) == None && Tap(4350, 32) == DoubleTap, "exact timing and distance limits are inclusive");

var gDesktop = new TapGesture(recognizeTaps: false);
gDesktop.OnPointerDown(0, 0, 0);
Check(gDesktop.OnPointerUp(5, 5, 15).Result == None && gDesktop.Tick(1000) == None, "desktop only tracks drag");

foreach (float height in new[] { 480f, 720f, 1080f, 1440f })
foreach (float scale in new[] { 0.8f, 1f, 1.5f })
foreach (int rows in new[] { 0, 1, 4, 16 })
{
    var layout = TouchHudLayout.Measure(height, scale, rows);
    Check(layout.ExpandedHeight <= height * 0.35f + 0.001f, "expanded HUD respects 35% over scale/viewport matrix");
    Check(layout.RowsPerPage >= 1 && layout.PageCount * layout.RowsPerPage >= rows, "all rows accessible");
    Check(layout.PageCount < 2 || layout.PagerHeight > 0, "paging possible when needed");
    if (height >= 1080) Check(layout.ActionHeight >= 80 && (layout.PageCount < 2 || layout.PagerHeight >= 80), "streaming targets at least 80px");
}
foreach (float height in new[] { 480f, 720f, 1080f, 1440f })
foreach (float scale in new[] { 0.8f, 1f, 1.5f })
{
    var paged = TouchHudLayout.Measure(height, scale, 16, quick: true);
    Check(paged.ExpandedHeight <= height * 0.35f + 0.001f, "quick pages respect cap across resolutions");
    Check(paged.TextPageCount * paged.RowsPerPage >= 16 && paged.PageCount == paged.TextPageCount + 1,
        "quick controls never replace a text page");
}
var quick = TouchHudLayout.Measure(1080, 1, 16, quick: true);
Check(quick.QuickHeight >= 80 && quick.PageCount == quick.TextPageCount + 1, "server actions have their own touch page");
Check(quick.ExpandedHeight <= 1080 * 0.35f, "server action page still respects cap");
var quickOnly = TouchHudLayout.Measure(1080, 1, 0, quick: true);
Check(quickOnly.PageCount == 1 && quickOnly.PagerHeight == 0, "server actions without rows need no pager");
var normal = TouchHudLayout.Measure(1080, 1, 16);
Check(normal.TitleHeight == 96 && normal.PageCount > 1, "1080p scale 1 title and pagination");
Check(normal.ExpandedAbove(1000, 1080) && !normal.ExpandedAbove(32, 1080), "dock up near bottom, down near top");
Config cfg = new();
Check(!cfg.HudTouchMode && cfg.HudTouchScale == 1f, "desktop by default");
Check(!System.Text.Json.JsonSerializer.Deserialize<Config>("{}")!.HudTouchMode, "legacy JSON with absent field keeps desktop mode");
Check(System.Text.Json.JsonSerializer.Deserialize<Config>("{\"hud_touch_mode\":true}")!.HudTouchMode, "explicit touch opt-in is respected");
foreach (var (input, expected) in new[] { (0f, 0.8f), (2f, 1.5f), (float.NaN, 1f), (1.2f, 1.2f) })
{
    cfg.HudTouchScale = input;
    cfg.ClampTimings();
    Check(cfg.HudTouchScale == expected, "config scale clamp");
}
var restored = System.Text.Json.JsonSerializer.Deserialize<Config>("""
    { "hud_touch_mode": true, "hud_touch_scale": 1.2, "start_visible": false, "start_detailed": true }
    """)!;
Check(restored.HudTouchMode && restored.HudTouchScale == 1.2f && !restored.StartVisible && restored.StartDetailed, "persisted touch and HUD state load");
var json = System.Text.Json.JsonSerializer.SerializeToElement(restored);
Check(json.GetProperty("hud_touch_mode").GetBoolean() && json.GetProperty("hud_touch_scale").GetSingle() == 1.2f
    && !json.GetProperty("start_visible").GetBoolean() && json.GetProperty("start_detailed").GetBoolean(), "HUD preferences save with stable JSON keys");
restored.ResetSettingsToDefaults();
Check(!restored.HudTouchMode && restored.HudTouchScale == 1f, "reset returns touch options to desktop defaults");

var pointer = new HudPointer();
var mouse = new PointerId(PointerKind.Mouse, 0);
var finger = new PointerId(PointerKind.Touch, 3);
var second = new PointerId(PointerKind.Touch, 4);
Check(pointer.Input(mouse, PointerPhase.Down, 200, 150, 0).Handled && pointer.Pressed, "mouse press highlights immediately");
Check(pointer.Input(mouse, PointerPhase.Up, 201, 150, 10).Handled && !pointer.Pressed && pointer.Tick(260) == SingleTap, "mouse routes single tap and clears press");
Check(pointer.Input(finger, PointerPhase.Down, 100, 100, 300).Handled, "native screen touch down");
Check(!pointer.Input(second, PointerPhase.Up, 100, 100, 305).Handled && pointer.Pressed, "other fingers cannot release capture");
Check(!pointer.Input(mouse, PointerPhase.Down, 100, 100, 305, emulated: true).Handled, "emulated mouse does not double-count touch");
Check(pointer.Input(finger, PointerPhase.Move, 120, 102, 310).Update == new TapUpdate(Dragging, 20, 2), "native drag is viewport-relative");
Check(pointer.Input(finger, PointerPhase.Up, 140, 103, 320).Update == new TapUpdate(DragEnded, 40, 3), "absolute viewport delta still correct after moving panel");
Check(pointer.Tick(600) == None, "native drag cannot tap");
pointer.Input(finger, PointerPhase.Down, 100, 100, 640);
pointer.Input(finger, PointerPhase.Up, 100, 100, 650);
pointer.Input(finger, PointerPhase.Down, 102, 100, 700);
Check(pointer.Input(finger, PointerPhase.Up, 102, 100, 710).Update.Result == DoubleTap && pointer.Tick(1000) == None, "native double tap cancels deferred single");
pointer.Input(finger, PointerPhase.Down, 100, 100, 1100);
Check(pointer.Input(finger, PointerPhase.Cancel, 105, 105, 1110).Handled && !pointer.Pressed && pointer.Tick(1500) == None, "cancel clears press without click");
var desktop = new HudPointer();
desktop.Input(mouse, PointerPhase.Down, 600, 500, 1500);
desktop.Input(mouse, PointerPhase.Up, 600, 500, 1510);
Check(desktop.Tick(1760) == SingleTap, "same title routing handles desktop single tap");
desktop.Input(mouse, PointerPhase.Down, 600, 500, 1800);
desktop.Input(mouse, PointerPhase.Up, 600, 500, 1810);
desktop.Input(mouse, PointerPhase.Down, 600, 500, 1850);
Check(desktop.Input(mouse, PointerPhase.Up, 600, 500, 1860).Update.Result == DoubleTap, "same title routing handles desktop double tap");
Check(ModelCompatibility.Classify("", "IRONCLAD") == ModelFit.Unfiltered && ModelCompatibility.Classify(null, "") == ModelFit.Unfiltered,
    "menu allows every checkpoint including unknown metadata");
foreach (string role in new[] { "IRONCLAD", "SILENT", "DEFECT", "NECROBINDER", "REGENT", "FOOL", "MODDED_ROLE" })
    Check(ModelCompatibility.Classify(role, " " + role.ToLowerInvariant() + " ") == ModelFit.Match, "matching role available: " + role);
Check(ModelCompatibility.Classify("SILENT", "IRONCLAD") == ModelFit.OtherRole, "other role disabled");
Check(ModelCompatibility.Classify("SILENT", null) == ModelFit.UnknownRole, "unknown target disabled during known run");
var models = new[] { new ModelOption("a.pt", "IRONCLAD", false, false), new ModelOption("b.pt", "", false, false),
    new ModelOption("c.pt", "SILENT", false, false), new ModelOption("d.pt", "SILENT", true, false, isDread: true) };
var duringRun = ModelCompatibility.Present(models, "SILENT");
Check(duringRun.Select(m => m.Option.Id).SequenceEqual(["c.pt", "d.pt", "a.pt", "b.pt"]),
    "matching models grouped first; server order and standard/Dread variants retained within each group");
Check(duringRun.Select(m => m.Selectable).SequenceEqual([true, true, false, false]), "only matching models are selectable during a known run");
Check(ModelCompatibility.Present(models, "").All(m => m.Selectable), "all models are selectable on the main menu");
Console.WriteLine($"PASS TapGesture / HudPointer / TouchHudLayout / Config / ModelCompatibility ({checks} checks)");
