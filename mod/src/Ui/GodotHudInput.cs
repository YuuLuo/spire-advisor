using Godot;

namespace SpireAdvisor.Ui;

/// <summary>Translates GUI-space events to stable viewport coordinates and consumes them at the hit surface.</summary>
internal static class GodotHudInput
{
    public static PointerUpdate Route(Control surface, HudPointer pointer, InputEvent input)
    {
        PointerId id;
        PointerPhase phase;
        Vector2 pos;
        switch (input)
        {
            case InputEventMouseButton m when m.ButtonIndex == MouseButton.Left:
                id = new(PointerKind.Mouse, 0);
                phase = m.Canceled ? PointerPhase.Cancel : m.Pressed ? PointerPhase.Down : PointerPhase.Up;
                pos = m.GlobalPosition;
                break;
            case InputEventMouseMotion m when pointer.Pressed:
                id = new(PointerKind.Mouse, 0);
                phase = PointerPhase.Move;
                pos = m.GlobalPosition;
                break;
            case InputEventScreenTouch t:
                id = new(PointerKind.Touch, t.Index);
                phase = t.Canceled ? PointerPhase.Cancel : t.Pressed ? PointerPhase.Down : PointerPhase.Up;
                // Godot localizes ScreenTouch/ScreenDrag.Position for gui_input; unlike mouse events they have no GlobalPosition.
                pos = surface.GetGlobalTransformWithCanvas() * t.Position;
                break;
            case InputEventScreenDrag d when pointer.Pressed:
                id = new(PointerKind.Touch, d.Index);
                phase = PointerPhase.Move;
                pos = surface.GetGlobalTransformWithCanvas() * d.Position;
                break;
            default:
                return default;
        }
        surface.AcceptEvent();
        return pointer.Input(id, phase, pos.X, pos.Y, (long)Time.GetTicksMsec(), input.Device == InputEvent.DeviceIdEmulation);
    }

    // BaseButton handles emulated mouse by itself. When emulation is off it needs a native-touch click path.
    public static void BindNativeButton(Button button)
    {
        int? index = null;
        button.VisibilityChanged += () => { if (!button.IsVisibleInTree()) index = null; };
        button.GuiInput += input =>
        {
            if (Input.EmulateMouseFromTouch || input is not InputEventScreenTouch t || t.Device == InputEvent.DeviceIdEmulation) return;
            button.AcceptEvent();
            if (t.Pressed && !t.Canceled)
            {
                if (index == null && !button.Disabled) index = t.Index;
                return;
            }
            if (index != t.Index) return;
            index = null;
            if (!t.Canceled && button.IsVisibleInTree() && !button.Disabled && new Rect2(Vector2.Zero, button.Size).HasPoint(t.Position))
                button.EmitSignal(BaseButton.SignalName.Pressed);
        };
    }
}
