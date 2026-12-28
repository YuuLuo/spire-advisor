namespace SpireAdvisor.Ui;

internal enum PointerKind { Mouse, Touch }
internal enum PointerPhase { Down, Move, Up, Cancel }
internal readonly record struct PointerId(PointerKind Kind, int Index);
internal readonly record struct PointerUpdate(bool Handled, TapUpdate Update);

/// <summary>Owns one physical pointer at a time. Events use viewport coordinates, never panel-local coordinates.</summary>
internal sealed class HudPointer(bool recognizeTaps = true)
{
    private readonly TapGesture _gesture = new(recognizeTaps);
    private PointerId? _owner;
    public bool Pressed => _gesture.Pressed;

    public PointerUpdate Input(PointerId pointer, PointerPhase phase, float x, float y, long now, bool emulated = false)
    {
        if (emulated) return default;
        if (phase == PointerPhase.Down)
        {
            if (_owner != null) return default;
            _owner = pointer;
            _gesture.OnPointerDown(x, y, now);
            return new(true, default);
        }
        if (_owner != pointer) return default;
        if (phase == PointerPhase.Move) return new(true, _gesture.OnPointerMove(x, y, now));
        _owner = null;
        if (phase == PointerPhase.Up) return new(true, _gesture.OnPointerUp(x, y, now));
        _gesture.Reset();
        return new(true, default);
    }

    public TapResult Tick(long now) => _gesture.Tick(now);
    public void Reset()
    {
        _owner = null;
        _gesture.Reset();
    }
}
