using System;
using Godot;

namespace SpireAdvisor.Ui;

/// <summary>An always-processing Godot node owned by each HUD, independent of Advisor/network lifecycle.</summary>
internal sealed class HudFrameDriver : IDisposable
{
    // The mod is not the game's Godot C# project: a plain compiled Node subclass has no attached Godot script.
    // Attach a tiny native Godot script so _process is registered by the engine on this node.
    internal const string ProcessScript = """
        extends Node
        var on_frame: Callable
        func _process(_delta: float) -> void:
            if on_frame.is_valid():
                on_frame.call()
        """;
    private readonly Node _node;
    private readonly SceneTree? _tree;
    private readonly Action _frame;
    private GDScript? _script;
    private bool _scriptAttached;

    public HudFrameDriver(Node parent, Action frame)
    {
        _frame = frame;
        _node = new Node { Name = "SpireAdvisorHudProcess", ProcessMode = Node.ProcessModeEnum.Always };
        parent.AddChild(_node);
        try
        {
            _script = new GDScript { SourceCode = ProcessScript };
            Error error = _script.Reload();
            if (error != Error.Ok) throw new InvalidOperationException($"GDScript reload: {error}");
            _node.SetScript(_script);
            if (_node.Get("on_frame").VariantType != Variant.Type.Callable)
                throw new InvalidOperationException("native HUD process property was not registered");
            _scriptAttached = true;
            _node.Set("on_frame", Callable.From(frame));
            _node.SetProcess(true);
        }
        catch (Exception ex)
        {
            // SceneTree.ProcessFrame also fires while paused, even if the host disables runtime script compilation.
            _node.SetProcess(false);
            _tree = parent.GetTree();
            _tree.ProcessFrame += _frame;
            Log.Warn($"HUD process fallback: {ex.Message}");
        }
    }

    public void Dispose()
    {
        if (_tree != null && GodotObject.IsInstanceValid(_tree)) _tree.ProcessFrame -= _frame;
        if (GodotObject.IsInstanceValid(_node))
        {
            _node.SetProcess(false);
            if (_scriptAttached) _node.Set("on_frame", default(Callable));
            _node.QueueFree();
        }
        _script?.Dispose();
    }
}
