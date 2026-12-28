using System.Collections.Generic;

namespace SpireAdvisor.Ui;

internal enum TapResult { None, SingleTap, DoubleTap, Dragging, DragEnded }
internal readonly record struct TapUpdate(TapResult Result, float DeltaX, float DeltaY);

/// <summary>Mouse/absolute touch recognizer; coordinates are viewport pixels and time is monotonic milliseconds.</summary>
internal sealed class TapGesture(bool recognizeTaps = true)
{
    public const float DragThresholdPx = 16f;
    public const long DoubleTapWindowMs = 250;
    public const float DoubleTapMaxDistancePx = 32f;

    // Distinct, far-apart taps keep their own deadlines. Only consecutive taps can form a pair.
    private readonly List<(float X, float Y, long Deadline)> _pending = new();
    private float _x, _y;
    private bool _dragging;
    public bool Pressed { get; private set; }

    public void OnPointerDown(float x, float y, long nowMs)
    {
        if (Pressed) return;
        Pressed = true;
        _x = x;
        _y = y;
    }

    public TapUpdate OnPointerMove(float x, float y, long nowMs)
    {
        if (!Pressed) return default;
        float dx = x - _x, dy = y - _y;
        if (!_dragging && dx * dx + dy * dy >= DragThresholdPx * DragThresholdPx)
        {
            _dragging = true;
            _pending.Clear();
        }
        return _dragging ? new(TapResult.Dragging, dx, dy) : default;
    }

    public TapUpdate OnPointerUp(float x, float y, long nowMs)
    {
        if (!Pressed) return default;
        TapUpdate move = OnPointerMove(x, y, nowMs);
        Pressed = false;
        if (_dragging)
        {
            _dragging = false;
            return move with { Result = TapResult.DragEnded };
        }
        if (!recognizeTaps) return default;
        if (_pending.Count > 0)
        {
            var (lastX, lastY, deadline) = _pending[^1];
            float dx = x - lastX, dy = y - lastY;
            if (nowMs <= deadline && dx * dx + dy * dy <= DoubleTapMaxDistancePx * DoubleTapMaxDistancePx)
            {
                _pending.RemoveAt(_pending.Count - 1);
                return new(TapResult.DoubleTap, 0, 0);
            }
        }
        _pending.Add((x, y, nowMs + DoubleTapWindowMs));
        return default;
    }

    public TapResult Tick(long nowMs)
    {
        if (Pressed || _pending.Count == 0 || nowMs < _pending[0].Deadline) return TapResult.None;
        _pending.RemoveAt(0);
        return TapResult.SingleTap;
    }

    public void Reset()
    {
        Pressed = false;
        _dragging = false;
        _pending.Clear();
    }
}
