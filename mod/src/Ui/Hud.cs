using System;
using System.Collections.Generic;
using Godot;

namespace SpireAdvisor.Ui;

/// <summary>One weighted factor bar inside the hover/click Thinking Card.</summary>
public sealed class ExplainFactor
{
    public string Label = "";
    public float Impact;
    public string Strength = "";
    public bool Positive;
}

/// <summary>Structured progressive-disclosure breakdown for a single recommended action.</summary>
public sealed class ExplainDetail
{
    public string Title = "";
    public string Verdict = "";
    public string VerdictTone = "neutral";
    public string Premise = "";
    public string CompareLabel = "";
    public List<ExplainFactor> Factors = new List<ExplainFactor>();
    public string Counter = "";
}

/// <summary>One row of the recommendation list.</summary>
public struct HudRow
{
    public string Text;
    public double Prob;
    public double DeltaLogit;
    public bool Banned;
    public bool Best;
    public bool Pending;
    public string? Reason;
    public bool RuleTop;
    public ExplainDetail? Detail;
}

/// <summary>
/// The in-game overlay: a CanvasLayer above the game UI with one dark, gold-trimmed panel in the style of the game's
/// own tooltips. No node subclass (a mod assembly has no Godot script glue): plain engine nodes, built once, updated in
/// place; dragging through the panel's gui_input signal. The panel only takes mouse input where it is drawn.
/// </summary>
public sealed class Hud
{
    public static readonly Color Gold = new Color(0.86f, 0.70f, 0.38f);
    public static readonly Color GoldDim = new Color(0.62f, 0.50f, 0.30f);
    public static readonly Color Cream = new Color(0.95f, 0.91f, 0.82f);
    public static readonly Color Muted = new Color(0.66f, 0.64f, 0.60f);
    public static readonly Color Good = new Color(0.47f, 0.84f, 0.52f);
    public static readonly Color Mid = new Color(0.96f, 0.77f, 0.33f);
    public static readonly Color Bad = new Color(0.92f, 0.43f, 0.35f);
    private static readonly Color BarBack = new Color(1f, 1f, 1f, 0.08f);
    private static readonly Color BarFill = new Color(0.36f, 0.70f, 0.78f, 0.95f);
    private static readonly Color BarBest = new Color(0.90f, 0.72f, 0.36f, 1f);

    /// <summary>The game's own fonts for the HUD (FontManager substitutes for zhs etc.); null = the project theme's default.</summary>
    public static Font? BodyFont, BoldFont;

    private const int MaxRows = 16;
    private const int MaxDetailFactors = 5;
    private const float BarWidth = 120f;
    private const float DetailBarWidth = 68f;
    private const float DetailCardWidth = 420f;

    private readonly CanvasLayer _layer;
    private readonly PanelContainer _panel;
    private readonly Label _title;
    private readonly Label _model;
    private readonly Label _keys;
    private readonly Button _settingsBtn;
    private readonly Label _win;
    private readonly Label _value;
    private readonly Label _hp;
    private readonly Label _floors;
    private readonly Label _latency;
    private readonly Label _context;
    private readonly PanelContainer _warningPanel;
    private readonly StyleBoxFlat _warningStyle;
    private readonly Label _warning;
    private bool _warningSevere;
    private readonly Label _status;
    private readonly PanelContainer _explainPanel;
    private readonly StyleBoxFlat _explainStyle;
    private readonly Label _premiseLabel;
    private readonly HBoxContainer _explainRow;
    private readonly Label _explainLabel;
    private readonly Label _explainHint;
    private int _explainTone;
    private readonly HBoxContainer _actionBar;
    private readonly Button[] _actionBtns = new Button[3];
    private readonly Action?[] _actionHandlers = new Action?[3];
    private string _actionSignature = "";
    private readonly VBoxContainer _rows;
    private readonly List<RowNodes> _rowNodes = new List<RowNodes>(MaxRows);
    private readonly Label _extraHeader;
    private readonly Label _footer;
    private readonly PanelContainer _detailCard;
    private readonly Label _detailTitle;
    private readonly Button _detailCloseBtn;
    private readonly PanelContainer _detailVerdictPanel;
    private readonly StyleBoxFlat _detailVerdictStyle;
    private readonly Label _detailVerdictLabel;
    private readonly Label _detailPremiseHeader;
    private readonly Label _detailPremiseLabel;
    private readonly Label _detailFactorsHeader;
    private readonly List<FactorNodes> _detailFactors = new List<FactorNodes>(MaxDetailFactors);
    private readonly PanelContainer _detailCounterPanel;
    private readonly Label _detailCounterHeader;
    private readonly Label _detailCounterLabel;
    private readonly Label _detailFooterHint;
    private readonly float _scale;
    private bool _dragging;
    private Vector2 _dragOffset;
    private int _hoveredRow = -1;
    private int _pinnedRow = -1;
    private string _rowsSig = "";
    private bool _resizeQueued;
    private bool _detailResizeQueued;

    public bool Detailed { get; private set; }

    public bool Visible => _layer.Visible;

    /// <summary>Called with the new position after a drag ends.</summary>
    public Action<Vector2>? Moved;

    /// <summary>Called when the user clicks the HUD header's Settings button.</summary>
    public Action? OpenSettings;

    private sealed class RowNodes
    {
        public int Index;
        public PanelContainer Root = null!;
        public StyleBoxFlat Style = null!;
        public Label Rank = null!;
        public Label Text = null!;
        public ColorRect Fill = null!;
        public Label Pct = null!;
        public Label Delta = null!;
        public Button InfoBtn = null!;
        public Label Reason = null!;
        public bool IsBest;
        public ExplainDetail? Detail;
    }

    private sealed class FactorNodes
    {
        public HBoxContainer Root = null!;
        public Label Sign = null!;
        public Label Text = null!;
        public ColorRect Fill = null!;
        public Label Strength = null!;
    }

    public Hud(Node parent, float scale, Vector2 position, bool visible, bool detailed)
    {
        _scale = scale;
        Detailed = detailed;
        _layer = new CanvasLayer { Layer = 90, Name = "SpireAdvisorHud" };
        parent.AddChild(_layer);
        _panel = new PanelContainer
        {
            Name = "Panel",
            MouseFilter = Control.MouseFilterEnum.Stop,
            CustomMinimumSize = new Vector2(460 * scale, 0),
        };
        StyleBoxFlat box = new StyleBoxFlat
        {
            BgColor = new Color(0.055f, 0.067f, 0.086f, 0.86f),
            BorderColor = new Color(Gold, 0.85f),
            ShadowColor = new Color(0f, 0f, 0f, 0.45f),
            ShadowSize = (int)(10 * scale),
        };
        box.SetBorderWidthAll(Math.Max(1, (int)(2 * scale)));
        box.SetCornerRadiusAll((int)(10 * scale));
        box.SetContentMarginAll(12 * scale);
        _panel.AddThemeStyleboxOverride("panel", box);
        _layer.AddChild(_panel);

        VBoxContainer v = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        v.AddThemeConstantOverride("separation", (int)(4 * scale));
        _panel.AddChild(v);

        HBoxContainer head = Row(v, 8);
        _title = MakeLabel(head, "◆ SpireAdvisor", 17, Gold, bold: true);
        _model = MakeLabel(head, "", 13, Muted);
        _model.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        _model.ClipText = true;
        _model.TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis;
        _keys = MakeLabel(head, "", 12, GoldDim);
        _settingsBtn = MakeHeaderButton(head, "⚙");
        _settingsBtn.Pressed += () => OpenSettings?.Invoke();

        HBoxContainer metrics = Row(v, 14);
        _win = MakeLabel(metrics, "", 18, Cream, bold: true);
        _value = MakeLabel(metrics, "", 15, Cream);
        _hp = MakeLabel(metrics, "", 15, Cream);
        _floors = MakeLabel(metrics, "", 15, Cream);
        _latency = MakeLabel(metrics, "", 13, Muted);

        _context = MakeLabel(v, "", 14, Gold);
        _context.ClipText = true;
        _context.TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis;

        _warningPanel = new PanelContainer { MouseFilter = Control.MouseFilterEnum.Ignore, Visible = false };
        _warningStyle = new StyleBoxFlat
        {
            BgColor = new Color(0.28f, 0.14f, 0.04f, 0.88f),
            BorderColor = new Color(Mid, 0.92f),
        };
        _warningStyle.SetBorderWidthAll(Math.Max(1, (int)(1 * scale)));
        _warningStyle.SetCornerRadiusAll(Math.Max(3, (int)(6 * scale)));
        _warningStyle.ContentMarginLeft = 8 * scale;
        _warningStyle.ContentMarginRight = 8 * scale;
        _warningStyle.ContentMarginTop = 4 * scale;
        _warningStyle.ContentMarginBottom = 4 * scale;
        _warningPanel.AddThemeStyleboxOverride("panel", _warningStyle);
        v.AddChild(_warningPanel);
        _warning = MakeLabel(_warningPanel, "", 13, Mid, bold: true);
        _warning.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        _warning.CustomMinimumSize = new Vector2(420 * scale, 0);

        _status = MakeLabel(v, "", 14, Mid);
        _status.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        _status.CustomMinimumSize = new Vector2(420 * scale, 0);
        _status.Visible = false;

        _actionBar = Row(v, 8);
        _actionBar.Visible = false;
        for (int i = 0; i < _actionBtns.Length; i++)
        {
            int slot = i;
            Button b = MakeHeaderButton(_actionBar, "");
            b.Visible = false;
            b.Pressed += () => _actionHandlers[slot]?.Invoke();
            _actionBtns[i] = b;
        }

        HSeparator sep = new HSeparator { MouseFilter = Control.MouseFilterEnum.Ignore };
        StyleBoxLine line = new StyleBoxLine { Color = new Color(Gold, 0.35f), Thickness = Math.Max(1, (int)scale) };
        sep.AddThemeStyleboxOverride("separator", line);
        v.AddChild(sep);

        _explainPanel = new PanelContainer { MouseFilter = Control.MouseFilterEnum.Ignore, Visible = false };
        _explainStyle = new StyleBoxFlat
        {
            BgColor = new Color(0.08f, 0.16f, 0.12f, 0.72f),
            BorderColor = new Color(Good, 0.55f),
        };
        _explainStyle.SetBorderWidthAll(Math.Max(1, (int)(1 * scale)));
        _explainStyle.SetCornerRadiusAll(Math.Max(3, (int)(5 * scale)));
        _explainStyle.ContentMarginLeft = 8 * scale;
        _explainStyle.ContentMarginRight = 8 * scale;
        _explainStyle.ContentMarginTop = 4 * scale;
        _explainStyle.ContentMarginBottom = 4 * scale;
        _explainPanel.AddThemeStyleboxOverride("panel", _explainStyle);
        v.AddChild(_explainPanel);

        VBoxContainer expV = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        expV.AddThemeConstantOverride("separation", Math.Max(2, (int)(2 * scale)));
        _explainPanel.AddChild(expV);

        _premiseLabel = MakeLabel(expV, "", 12, new Color(0.76f, 0.90f, 0.96f));
        _premiseLabel.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        _premiseLabel.CustomMinimumSize = new Vector2(420 * scale, 0);
        _premiseLabel.Visible = false;

        _explainRow = Row(expV, 6);
        _explainLabel = MakeLabel(_explainRow, "", 12, Good, bold: true);
        _explainLabel.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        _explainLabel.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        _explainLabel.CustomMinimumSize = new Vector2(310 * scale, 0);
        _explainHint = MakeLabel(_explainRow, "", 11, Muted);
        _explainHint.Visible = false;

        _rows = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        _rows.AddThemeConstantOverride("separation", (int)(2 * scale));
        v.AddChild(_rows);
        for (int i = 0; i < MaxRows; i++)
        {
            _rowNodes.Add(MakeRow(_rows, i));
        }
        _extraHeader = MakeLabel(v, "", 12, Muted);
        _footer = MakeLabel(v, "", 12, Muted);
        _footer.ClipText = true;
        _footer.TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis;

        // ---- Plan 2: Floating Thinking Card Popover (on hover or '?' pin) ----
        _detailCard = new PanelContainer
        {
            Name = "ThinkingCard",
            MouseFilter = Control.MouseFilterEnum.Ignore,
            Visible = false,
            CustomMinimumSize = new Vector2(DetailCardWidth * scale, 0),
        };
        StyleBoxFlat dbox = new StyleBoxFlat
        {
            BgColor = new Color(0.045f, 0.056f, 0.078f, 0.96f),
            BorderColor = new Color(Gold, 0.88f),
            ShadowColor = new Color(0f, 0f, 0f, 0.65f),
            ShadowSize = (int)(12 * scale),
        };
        dbox.SetBorderWidthAll(Math.Max(1, (int)(2 * scale)));
        dbox.SetCornerRadiusAll((int)(10 * scale));
        dbox.SetContentMarginAll(12 * scale);
        _detailCard.AddThemeStyleboxOverride("panel", dbox);
        _layer.AddChild(_detailCard);

        VBoxContainer dv = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        dv.AddThemeConstantOverride("separation", (int)(6 * scale));
        _detailCard.AddChild(dv);

        HBoxContainer dHead = Row(dv, 8);
        _detailTitle = MakeLabel(dHead, "", 14, Gold, bold: true);
        _detailTitle.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        _detailTitle.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        _detailTitle.CustomMinimumSize = new Vector2(340 * scale, 0);
        _detailCloseBtn = MakeHeaderButton(dHead, "×");
        _detailCloseBtn.Visible = false;
        _detailCloseBtn.Pressed += () => HideDetailCard(unpin: true);

        _detailVerdictPanel = new PanelContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        _detailVerdictStyle = new StyleBoxFlat
        {
            BgColor = new Color(0.08f, 0.17f, 0.12f, 0.85f),
            BorderColor = new Color(Good, 0.60f),
        };
        _detailVerdictStyle.SetBorderWidthAll(Math.Max(1, (int)(1 * scale)));
        _detailVerdictStyle.SetCornerRadiusAll(Math.Max(3, (int)(5 * scale)));
        _detailVerdictStyle.ContentMarginLeft = 8 * scale;
        _detailVerdictStyle.ContentMarginRight = 8 * scale;
        _detailVerdictStyle.ContentMarginTop = 3 * scale;
        _detailVerdictStyle.ContentMarginBottom = 3 * scale;
        _detailVerdictPanel.AddThemeStyleboxOverride("panel", _detailVerdictStyle);
        dv.AddChild(_detailVerdictPanel);
        _detailVerdictLabel = MakeLabel(_detailVerdictPanel, "", 12, Good, bold: true);
        _detailVerdictLabel.AutowrapMode = TextServer.AutowrapMode.WordSmart;

        _detailPremiseHeader = MakeLabel(dv, "", 11, GoldDim, bold: true);
        _detailPremiseLabel = MakeLabel(dv, "", 12, Cream);
        _detailPremiseLabel.AutowrapMode = TextServer.AutowrapMode.WordSmart;

        _detailFactorsHeader = MakeLabel(dv, "", 11, GoldDim, bold: true);
        VBoxContainer fBox = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        fBox.AddThemeConstantOverride("separation", Math.Max(3, (int)(4 * scale)));
        dv.AddChild(fBox);
        for (int i = 0; i < MaxDetailFactors; i++)
        {
            _detailFactors.Add(MakeFactorRow(fBox));
        }

        _detailCounterPanel = new PanelContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        StyleBoxFlat cStyle = new StyleBoxFlat
        {
            BgColor = new Color(0.18f, 0.13f, 0.05f, 0.65f),
            BorderColor = new Color(Mid, 0.50f),
        };
        cStyle.SetBorderWidthAll(Math.Max(1, (int)(1 * scale)));
        cStyle.SetCornerRadiusAll(Math.Max(3, (int)(6 * scale)));
        cStyle.ContentMarginLeft = 8 * scale;
        cStyle.ContentMarginRight = 8 * scale;
        cStyle.ContentMarginTop = 5 * scale;
        cStyle.ContentMarginBottom = 5 * scale;
        _detailCounterPanel.AddThemeStyleboxOverride("panel", cStyle);
        dv.AddChild(_detailCounterPanel);
        VBoxContainer cv = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        cv.AddThemeConstantOverride("separation", Math.Max(1, (int)(2 * scale)));
        _detailCounterPanel.AddChild(cv);
        _detailCounterHeader = MakeLabel(cv, "", 11, Mid, bold: true);
        _detailCounterLabel = MakeLabel(cv, "", 12, new Color(0.96f, 0.91f, 0.78f));
        _detailCounterLabel.AutowrapMode = TextServer.AutowrapMode.WordSmart;

        _detailFooterHint = MakeLabel(dv, "", 11, Muted);
        _detailFooterHint.HorizontalAlignment = HorizontalAlignment.Right;

        _panel.GuiInput += OnGuiInput;
        _layer.Visible = visible;
        _panel.ResetSize();
        Vector2 vp = parent.GetViewport()?.GetVisibleRect().Size ?? Vector2.Zero;
        if (vp.X <= 0 || vp.Y <= 0)
        {
            vp = new Vector2(1920, 1080);
        }
        if (position.X < 0)
        {
            position = new Vector2(vp.X - 560 * scale - 24, position.Y);
        }
        position.X = Math.Clamp(position.X, 0, Math.Max(0, vp.X - 180 * scale));
        position.Y = Math.Clamp(position.Y, 0, Math.Max(0, vp.Y - 80 * scale));
        _panel.Position = position;
        _panel.CustomMinimumSize = new Vector2(520 * scale, 0);
        SetKeysHint("F7", "F8", "F11");
    }

    public Vector2 Position => _panel.Position;

    public void SetKeysHint(string detail, string toggle, string settings = "F11")
    {
        bool zh = SpireAdvisor.Decisions.Labels.Chinese;
        _keys.Text = zh ? $"{detail} 详情 · {toggle} 隐藏" : $"{detail} details · {toggle} hide";
        _settingsBtn.Text = zh ? $"⚙ 设置({settings})" : $"⚙ Settings({settings})";
        _settingsBtn.TooltipText = zh ? $"打开 SpireAdvisor 时长与偏好设置 ({settings})" : $"Open SpireAdvisor timing & preferences ({settings})";
    }

    private Button MakeHeaderButton(Control parent, string text)
    {
        Button b = new Button
        {
            Text = text,
            FocusMode = Control.FocusModeEnum.None,
            MouseFilter = Control.MouseFilterEnum.Stop,
            MouseDefaultCursorShape = Control.CursorShape.PointingHand,
        };
        Font? font = BodyFont;
        if (font != null)
        {
            b.AddThemeFontOverride("font", font);
        }
        b.AddThemeFontSizeOverride("font_size", Math.Max(10, (int)(12 * _scale)));
        b.AddThemeColorOverride("font_color", Gold);
        b.AddThemeColorOverride("font_hover_color", Cream);
        b.AddThemeColorOverride("font_pressed_color", Cream);

        StyleBoxFlat MakeBtnBox(Color bg, Color border)
        {
            StyleBoxFlat sb = new StyleBoxFlat { BgColor = bg, BorderColor = border };
            sb.SetBorderWidthAll(Math.Max(1, (int)(1 * _scale)));
            sb.SetCornerRadiusAll(Math.Max(3, (int)(5 * _scale)));
            sb.ContentMarginLeft = 7 * _scale;
            sb.ContentMarginRight = 7 * _scale;
            sb.ContentMarginTop = 2 * _scale;
            sb.ContentMarginBottom = 2 * _scale;
            return sb;
        }

        b.AddThemeStyleboxOverride("normal", MakeBtnBox(new Color(Gold, 0.10f), new Color(Gold, 0.50f)));
        b.AddThemeStyleboxOverride("hover", MakeBtnBox(new Color(Gold, 0.24f), new Color(Gold, 0.90f)));
        b.AddThemeStyleboxOverride("pressed", MakeBtnBox(new Color(Gold, 0.34f), Gold));
        parent.AddChild(b);
        return b;
    }

    public void Toggle()
    {
        _layer.Visible = !_layer.Visible;
        if (!_layer.Visible)
        {
            _dragging = false;
            HideDetailCard(unpin: true);
        }
    }

    public void SetVisible(bool visible)
    {
        _layer.Visible = visible;
        if (!visible)
        {
            _dragging = false;
            HideDetailCard(unpin: true);
        }
    }

    private void ResetSize()
    {
        ApplyPanelFit();
        if (!_resizeQueued)
        {
            _resizeQueued = true;
            Callable.From(FitPanelDeferred).CallDeferred();
        }
    }

    private void FitPanelDeferred()
    {
        _resizeQueued = false;
        if (!GodotObject.IsInstanceValid(_panel))
        {
            return;
        }
        ApplyPanelFit();
    }

    private void ApplyPanelFit()
    {
        _panel.ResetSize();
        Vector2 minSz = _panel.GetCombinedMinimumSize();
        if (minSz.Y > 0)
        {
            _panel.Size = new Vector2(Math.Max(_panel.Size.X, minSz.X), minSz.Y);
        }
        Vector2 vp = _panel.GetViewportRect().Size;
        if (vp.X <= 0 || vp.Y <= 0)
        {
            return;
        }
        Vector2 sz = _panel.Size;
        Vector2 p = _panel.Position;
        p.X = Math.Clamp(p.X, 0, Math.Max(0, vp.X - sz.X));
        p.Y = Math.Clamp(p.Y, 0, Math.Max(0, vp.Y - sz.Y));
        _panel.Position = p;
        if (_detailCard.Visible)
        {
            int active = _pinnedRow >= 0 ? _pinnedRow : _hoveredRow;
            if (active >= 0)
            {
                PositionDetailCard(active);
            }
        }
    }

    public void ToggleDetail() => Detailed = !Detailed;

    private HBoxContainer Row(Control parent, int sep)
    {
        HBoxContainer h = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        h.AddThemeConstantOverride("separation", (int)(sep * _scale));
        parent.AddChild(h);
        return h;
    }

    private Label MakeLabel(Control parent, string text, int size, Color color, bool bold = false)
    {
        Label l = new Label { Text = text, MouseFilter = Control.MouseFilterEnum.Ignore, VerticalAlignment = VerticalAlignment.Center };
        Font? font = bold ? BoldFont ?? BodyFont : BodyFont;
        if (font != null)
        {
            l.AddThemeFontOverride("font", font);
        }
        l.AddThemeFontSizeOverride("font_size", (int)(size * _scale));
        l.AddThemeColorOverride("font_color", color);
        l.AddThemeColorOverride("font_outline_color", new Color(0f, 0f, 0f, 0.85f));
        l.AddThemeConstantOverride("outline_size", Math.Max(1, (int)(3 * _scale)));
        parent.AddChild(l);
        return l;
    }

    private Button MakeRowInfoButton(Control parent)
    {
        Button b = new Button
        {
            Text = "?",
            FocusMode = Control.FocusModeEnum.None,
            MouseFilter = Control.MouseFilterEnum.Stop,
            MouseDefaultCursorShape = Control.CursorShape.PointingHand,
            CustomMinimumSize = new Vector2(20 * _scale, 18 * _scale),
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            Visible = false,
        };
        Font? font = BoldFont ?? BodyFont;
        if (font != null)
        {
            b.AddThemeFontOverride("font", font);
        }
        b.AddThemeFontSizeOverride("font_size", Math.Max(10, (int)(11 * _scale)));
        b.AddThemeColorOverride("font_color", new Color(0.76f, 0.88f, 0.96f));
        b.AddThemeColorOverride("font_hover_color", Gold);
        b.AddThemeColorOverride("font_pressed_color", Cream);

        StyleBoxFlat Box(Color bg, Color border)
        {
            StyleBoxFlat sb = new StyleBoxFlat { BgColor = bg, BorderColor = border };
            sb.SetBorderWidthAll(Math.Max(1, (int)(1 * _scale)));
            sb.SetCornerRadiusAll((int)(4 * _scale));
            sb.ContentMarginLeft = 4 * _scale;
            sb.ContentMarginRight = 4 * _scale;
            sb.ContentMarginTop = 0;
            sb.ContentMarginBottom = 0;
            return sb;
        }

        b.AddThemeStyleboxOverride("normal", Box(new Color(0.14f, 0.22f, 0.30f, 0.65f), new Color(0.55f, 0.72f, 0.85f, 0.55f)));
        b.AddThemeStyleboxOverride("hover", Box(new Color(Gold, 0.24f), new Color(Gold, 0.92f)));
        b.AddThemeStyleboxOverride("pressed", Box(new Color(Gold, 0.38f), Gold));
        parent.AddChild(b);
        return b;
    }

    private FactorNodes MakeFactorRow(Control parent)
    {
        FactorNodes fn = new FactorNodes();
        fn.Root = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore, Visible = false };
        fn.Root.AddThemeConstantOverride("separation", (int)(6 * _scale));
        parent.AddChild(fn.Root);

        fn.Sign = MakeLabel(fn.Root, "+", 13, Good, bold: true);
        fn.Sign.CustomMinimumSize = new Vector2(14 * _scale, 0);
        fn.Sign.SizeFlagsVertical = Control.SizeFlags.ShrinkCenter;

        fn.Text = MakeLabel(fn.Root, "", 12, Cream);
        fn.Text.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        fn.Text.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        fn.Text.CustomMinimumSize = new Vector2(210 * _scale, 0);

        Control bar = new Control
        {
            CustomMinimumSize = new Vector2(DetailBarWidth * _scale, 8 * _scale),
            MouseFilter = Control.MouseFilterEnum.Ignore,
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
        };
        ColorRect back = new ColorRect
        {
            Color = new Color(1f, 1f, 1f, 0.10f),
            MouseFilter = Control.MouseFilterEnum.Ignore,
            Size = new Vector2(DetailBarWidth * _scale, 8 * _scale),
        };
        fn.Fill = new ColorRect
        {
            Color = Good,
            MouseFilter = Control.MouseFilterEnum.Ignore,
            Size = new Vector2(0, 8 * _scale),
        };
        bar.AddChild(back);
        bar.AddChild(fn.Fill);
        fn.Root.AddChild(bar);

        fn.Strength = MakeLabel(fn.Root, "", 11, Good, bold: true);
        fn.Strength.CustomMinimumSize = new Vector2(54 * _scale, 0);
        fn.Strength.HorizontalAlignment = HorizontalAlignment.Right;
        fn.Strength.SizeFlagsVertical = Control.SizeFlags.ShrinkCenter;
        return fn;
    }

    private RowNodes MakeRow(Control parent, int idx)
    {
        RowNodes r = new RowNodes { Index = idx };
        r.Root = new PanelContainer { MouseFilter = Control.MouseFilterEnum.Pass };
        r.Style = new StyleBoxFlat { BgColor = new Color(0, 0, 0, 0), BorderColor = new Color(0, 0, 0, 0) };
        r.Style.SetBorderWidthAll(Math.Max(1, (int)(1 * _scale)));
        r.Style.SetCornerRadiusAll((int)(5 * _scale));
        r.Style.ContentMarginLeft = 6 * _scale;
        r.Style.ContentMarginRight = 6 * _scale;
        r.Style.ContentMarginTop = 2 * _scale;
        r.Style.ContentMarginBottom = 2 * _scale;
        r.Root.AddThemeStyleboxOverride("panel", r.Style);
        r.Root.MouseEntered += () => OnRowHoverEnter(idx);
        r.Root.MouseExited += () => OnRowHoverExit(idx);
        parent.AddChild(r.Root);
        VBoxContainer rv = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        rv.AddThemeConstantOverride("separation", Math.Max(1, (int)(1 * _scale)));
        r.Root.AddChild(rv);
        HBoxContainer h = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        h.AddThemeConstantOverride("separation", (int)(8 * _scale));
        rv.AddChild(h);
        r.Rank = MakeLabel(h, "", 14, GoldDim);
        r.Rank.CustomMinimumSize = new Vector2(22 * _scale, 0);
        r.Text = MakeLabel(h, "", 15, Cream);
        r.Text.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        r.Text.ClipText = true;
        r.Text.TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis;
        r.Text.CustomMinimumSize = new Vector2(185 * _scale, 0);
        Control bar = new Control { CustomMinimumSize = new Vector2(BarWidth * _scale, 10 * _scale), MouseFilter = Control.MouseFilterEnum.Ignore, SizeFlagsVertical = Control.SizeFlags.ShrinkCenter };
        ColorRect back = new ColorRect { Color = BarBack, MouseFilter = Control.MouseFilterEnum.Ignore, Size = new Vector2(BarWidth * _scale, 10 * _scale) };
        r.Fill = new ColorRect { Color = BarFill, MouseFilter = Control.MouseFilterEnum.Ignore, Size = new Vector2(0, 10 * _scale) };
        bar.AddChild(back);
        bar.AddChild(r.Fill);
        h.AddChild(bar);
        r.Pct = MakeLabel(h, "", 15, Cream);
        r.Pct.CustomMinimumSize = new Vector2(58 * _scale, 0);
        r.Pct.HorizontalAlignment = HorizontalAlignment.Right;
        r.Delta = MakeLabel(h, "", 12, Muted);
        r.Delta.CustomMinimumSize = new Vector2(50 * _scale, 0);
        r.Delta.HorizontalAlignment = HorizontalAlignment.Right;
        r.InfoBtn = MakeRowInfoButton(h);
        r.InfoBtn.Pressed += () => OnRowPinToggle(idx);
        r.InfoBtn.MouseEntered += () => OnRowHoverEnter(idx);
        r.InfoBtn.MouseExited += () => OnRowHoverExit(idx);
        r.Reason = MakeLabel(rv, "", 12, new Color(0.76f, 0.84f, 0.90f));
        r.Reason.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        r.Reason.CustomMinimumSize = new Vector2(420 * _scale, 0);
        r.Reason.Visible = false;
        r.Root.Visible = false;
        return r;
    }

    private void OnRowHoverEnter(int idx)
    {
        if (idx < 0 || idx >= _rowNodes.Count || !_rowNodes[idx].Root.Visible || _rowNodes[idx].Detail == null)
        {
            return;
        }
        _hoveredRow = idx;
        if (_pinnedRow < 0)
        {
            RefreshDetailCard();
        }
    }

    private void OnRowHoverExit(int idx)
    {
        if (idx >= 0 && idx < _rowNodes.Count && _rowNodes[idx].Root.Visible)
        {
            Vector2 mpos = _rowNodes[idx].Root.GetGlobalMousePosition();
            if (_rowNodes[idx].Root.GetGlobalRect().HasPoint(mpos))
            {
                return;
            }
        }
        if (_hoveredRow == idx)
        {
            _hoveredRow = -1;
            if (_pinnedRow < 0)
            {
                RefreshDetailCard();
            }
        }
    }

    private void OnRowPinToggle(int idx)
    {
        if (idx < 0 || idx >= _rowNodes.Count || !_rowNodes[idx].Root.Visible || _rowNodes[idx].Detail == null)
        {
            return;
        }
        if (_pinnedRow == idx)
        {
            _pinnedRow = -1;
            _hoveredRow = -1;
        }
        else
        {
            _pinnedRow = idx;
        }
        RefreshDetailCard();
    }

    private void HideDetailCard(bool unpin)
    {
        if (unpin)
        {
            _pinnedRow = -1;
            _hoveredRow = -1;
        }
        _detailCard.Visible = false;
        _detailCard.MouseFilter = Control.MouseFilterEnum.Ignore;
        _detailCloseBtn.Visible = false;
        RefreshRowHighlights();
    }

    private void RefreshRowHighlights()
    {
        int active = _pinnedRow >= 0 ? _pinnedRow : _hoveredRow;
        for (int i = 0; i < _rowNodes.Count; i++)
        {
            RowNodes r = _rowNodes[i];
            if (!r.Root.Visible)
            {
                continue;
            }
            bool isActive = i == active && r.Detail != null;
            bool isPinned = i == _pinnedRow && r.Detail != null;
            if (isPinned)
            {
                r.Style.BgColor = new Color(Gold, 0.22f);
                r.Style.BorderColor = new Color(Gold, 0.85f);
            }
            else if (isActive)
            {
                r.Style.BgColor = r.IsBest ? new Color(Gold, 0.19f) : new Color(0.22f, 0.36f, 0.46f, 0.28f);
                r.Style.BorderColor = new Color(0.55f, 0.78f, 0.92f, 0.68f);
            }
            else
            {
                r.Style.BgColor = r.IsBest ? new Color(Gold, 0.13f) : new Color(0, 0, 0, 0);
                r.Style.BorderColor = new Color(0, 0, 0, 0);
            }
            if (r.InfoBtn.Visible)
            {
                r.InfoBtn.Text = isPinned ? "×" : "?";
            }
        }
    }

    private void RefreshDetailCard()
    {
        int active = _pinnedRow >= 0 ? _pinnedRow : _hoveredRow;
        if (!_layer.Visible || active < 0 || active >= _rowNodes.Count || !_rowNodes[active].Root.Visible || _rowNodes[active].Detail == null)
        {
            HideDetailCard(unpin: _pinnedRow >= 0);
            return;
        }
        ExplainDetail d = _rowNodes[active].Detail!;
        bool zh = SpireAdvisor.Decisions.Labels.Chinese;
        bool pinned = _pinnedRow == active;

        _detailTitle.Text = d.Title;
        _detailCloseBtn.Visible = pinned;
        _detailCard.MouseFilter = pinned ? Control.MouseFilterEnum.Stop : Control.MouseFilterEnum.Ignore;

        bool hasVerdict = !string.IsNullOrEmpty(d.Verdict);
        _detailVerdictPanel.Visible = hasVerdict;
        if (hasVerdict)
        {
            _detailVerdictLabel.Text = d.Verdict;
            if (d.VerdictTone == "agree")
            {
                _detailVerdictStyle.BgColor = new Color(0.08f, 0.18f, 0.12f, 0.88f);
                _detailVerdictStyle.BorderColor = new Color(Good, 0.65f);
                _detailVerdictLabel.AddThemeColorOverride("font_color", Good);
            }
            else if (d.VerdictTone == "disagree")
            {
                _detailVerdictStyle.BgColor = new Color(0.26f, 0.15f, 0.04f, 0.90f);
                _detailVerdictStyle.BorderColor = new Color(Mid, 0.82f);
                _detailVerdictLabel.AddThemeColorOverride("font_color", Mid);
            }
            else
            {
                _detailVerdictStyle.BgColor = new Color(0.10f, 0.14f, 0.19f, 0.85f);
                _detailVerdictStyle.BorderColor = new Color(GoldDim, 0.55f);
                _detailVerdictLabel.AddThemeColorOverride("font_color", new Color(0.78f, 0.86f, 0.94f));
            }
        }

        bool hasPremise = !string.IsNullOrEmpty(d.Premise);
        _detailPremiseHeader.Visible = hasPremise;
        _detailPremiseLabel.Visible = hasPremise;
        if (hasPremise)
        {
            _detailPremiseHeader.Text = zh ? "【你这一局的当前情况】" : "[Your Current Run State]";
            _detailPremiseLabel.Text = d.Premise;
        }

        int fCount = Math.Min(d.Factors.Count, MaxDetailFactors);
        _detailFactorsHeader.Visible = fCount > 0;
        if (fCount > 0)
        {
            string cmp = string.IsNullOrEmpty(d.CompareLabel)
                ? (zh ? "本步拉分拆解" : "Key Drivers")
                : d.CompareLabel;
            _detailFactorsHeader.Text = zh ? $"【{cmp}】" : $"[{cmp}]";
        }
        for (int i = 0; i < MaxDetailFactors; i++)
        {
            FactorNodes fn = _detailFactors[i];
            if (i < fCount)
            {
                ExplainFactor ef = d.Factors[i];
                Color col = ef.Positive ? Good : Bad;
                fn.Root.Visible = true;
                fn.Sign.Text = ef.Positive ? "+" : "−";
                fn.Sign.AddThemeColorOverride("font_color", col);
                fn.Text.Text = ef.Label;
                float fw = Math.Clamp(ef.Impact, 0.12f, 1.0f) * DetailBarWidth * _scale;
                fn.Fill.Size = new Vector2(fw, 8 * _scale);
                fn.Fill.Color = col;
                fn.Strength.Text = ef.Strength;
                fn.Strength.AddThemeColorOverride("font_color", col);
            }
            else
            {
                fn.Root.Visible = false;
            }
        }

        bool hasCounter = !string.IsNullOrEmpty(d.Counter);
        _detailCounterPanel.Visible = hasCounter;
        if (hasCounter)
        {
            _detailCounterHeader.Text = zh ? "【什么时候你可以不听 AI？】" : "[When You Can Override AI]";
            _detailCounterLabel.Text = d.Counter;
        }

        _detailFooterHint.Visible = true;
        _detailFooterHint.Text = pinned
            ? (zh ? "已固定 · 点击行末 × 或卡片右上角关闭" : "Pinned · click × to close")
            : (zh ? "点击行末 ? 可固定此卡片" : "Click ? on row to pin");

        _detailCard.Visible = true;
        PositionDetailCard(active);
        if (!_detailResizeQueued)
        {
            _detailResizeQueued = true;
            Callable.From(FitDetailDeferred).CallDeferred();
        }
        RefreshRowHighlights();
    }

    private void FitDetailDeferred()
    {
        _detailResizeQueued = false;
        if (!GodotObject.IsInstanceValid(_detailCard) || !_detailCard.Visible)
        {
            return;
        }
        int active = _pinnedRow >= 0 ? _pinnedRow : _hoveredRow;
        if (active >= 0)
        {
            PositionDetailCard(active);
        }
    }

    private void PositionDetailCard(int rowIndex)
    {
        _detailCard.ResetSize();
        Vector2 minSz = _detailCard.GetCombinedMinimumSize();
        if (minSz.Y > 0)
        {
            _detailCard.Size = new Vector2(Math.Max(_detailCard.Size.X, minSz.X), minSz.Y);
        }
        Vector2 vp = _panel.GetViewportRect().Size;
        if (vp.X <= 0 || vp.Y <= 0)
        {
            vp = new Vector2(1920, 1080);
        }
        Vector2 cardSz = _detailCard.Size;
        float cardW = Math.Max(cardSz.X, DetailCardWidth * _scale);
        float cardH = cardSz.Y;
        float gap = 10 * _scale;

        float x;
        if (_panel.Position.X >= cardW + gap + 8)
        {
            x = _panel.Position.X - cardW - gap;
        }
        else if (_panel.Position.X + _panel.Size.X + gap + cardW + 8 <= vp.X)
        {
            x = _panel.Position.X + _panel.Size.X + gap;
        }
        else
        {
            x = Math.Max(8, _panel.Position.X - cardW - gap);
        }
        x = Math.Clamp(x, 8, Math.Max(8, vp.X - cardW - 8));

        float targetY = _panel.Position.Y;
        if (rowIndex >= 0 && rowIndex < _rowNodes.Count && _rowNodes[rowIndex].Root.Visible)
        {
            targetY = _rowNodes[rowIndex].Root.GlobalPosition.Y - 12 * _scale;
        }
        float y = Math.Clamp(targetY, 8, Math.Max(8, vp.Y - cardH - 8));
        _detailCard.Position = new Vector2(x, y);
    }

    private void OnGuiInput(InputEvent e)
    {
        if (e is InputEventMouseButton mb && mb.ButtonIndex == MouseButton.Left)
        {
            if (mb.Pressed)
            {
                _dragging = true;
                _dragOffset = mb.GlobalPosition - _panel.Position;
            }
            else if (_dragging)
            {
                _dragging = false;
                Moved?.Invoke(_panel.Position);
            }
            _panel.AcceptEvent();
        }
        else if (e is InputEventMouseMotion mm && _dragging)
        {
            Vector2 vp = _panel.GetViewportRect().Size;
            Vector2 p = mm.GlobalPosition - _dragOffset;
            p.X = Math.Clamp(p.X, 0, Math.Max(0, vp.X - _panel.Size.X));
            p.Y = Math.Clamp(p.Y, 0, Math.Max(0, vp.Y - 40));
            _panel.Position = p;
            if (_detailCard.Visible)
            {
                int active = _pinnedRow >= 0 ? _pinnedRow : _hoveredRow;
                if (active >= 0)
                {
                    PositionDetailCard(active);
                }
            }
            _panel.AcceptEvent();
        }
    }

    public void SetModel(string text) => _model.Text = text;

    public void SetWarning(string? text, bool severe = false)
    {
        bool vis = !string.IsNullOrEmpty(text);
        string t = text ?? "";
        if (_warningPanel.Visible != vis || _warning.Text != t || _warningSevere != severe)
        {
            _warningPanel.Visible = vis;
            _warning.Text = t;
            _warningSevere = severe;
            Color accent = severe ? Bad : Mid;
            _warningStyle.BgColor = severe
                ? new Color(0.30f, 0.07f, 0.06f, 0.92f)
                : new Color(0.28f, 0.14f, 0.04f, 0.88f);
            _warningStyle.BorderColor = new Color(accent, 0.92f);
            _warning.AddThemeColorOverride("font_color", accent);
            ResetSize();
        }
    }

    public void SetStatus(string? text)
    {
        bool vis = !string.IsNullOrEmpty(text);
        string t = text ?? "";
        if (_status.Visible != vis || _status.Text != t)
        {
            _status.Visible = vis;
            _status.Text = t;
            ResetSize();
        }
    }

    public void SetQuickActions(IReadOnlyList<(string Label, Action OnClick)>? actions)
    {
        int count = actions == null ? 0 : Math.Min(actions.Count, _actionBtns.Length);
        string sig = count == 0 ? "" : string.Join("|", System.Linq.Enumerable.Take(System.Linq.Enumerable.Select(actions!, a => a.Label), count));
        if (sig == _actionSignature)
        {
            for (int i = 0; i < count; i++)
            {
                _actionHandlers[i] = actions![i].OnClick;
            }
            return;
        }
        _actionSignature = sig;
        _actionBar.Visible = count > 0;
        for (int i = 0; i < _actionBtns.Length; i++)
        {
            if (i < count)
            {
                _actionBtns[i].Text = actions![i].Label;
                _actionBtns[i].Visible = true;
                _actionHandlers[i] = actions[i].OnClick;
            }
            else
            {
                _actionBtns[i].Visible = false;
                _actionHandlers[i] = null;
            }
        }
        ResetSize();
    }

    public void SetContext(string text) => _context.Text = text;

    public void SetExplainBanner(string? text, bool? ruleAgrees, string? premise = null)
    {
        bool hasSummary = !string.IsNullOrEmpty(text);
        bool hasPremise = !string.IsNullOrEmpty(premise);
        bool vis = hasSummary || hasPremise;
        bool zh = SpireAdvisor.Decisions.Labels.Chinese;
        string t = text ?? "";
        string p = hasPremise ? premise! : "";
        int tone = ruleAgrees == true ? 1 : ruleAgrees == false ? 2 : 0;
        if (_explainPanel.Visible != vis || _explainLabel.Text != t || _premiseLabel.Text != p || _explainTone != tone)
        {
            _explainPanel.Visible = vis;
            _premiseLabel.Visible = hasPremise;
            _premiseLabel.Text = p;
            _explainRow.Visible = hasSummary;
            _explainLabel.Text = t;
            _explainTone = tone;
            if (tone == 1)
            {
                _explainStyle.BgColor = new Color(0.08f, 0.17f, 0.12f, 0.78f);
                _explainStyle.BorderColor = new Color(Good, 0.62f);
                _explainLabel.AddThemeColorOverride("font_color", Good);
            }
            else if (tone == 2)
            {
                _explainStyle.BgColor = new Color(0.24f, 0.15f, 0.04f, 0.84f);
                _explainStyle.BorderColor = new Color(Mid, 0.78f);
                _explainLabel.AddThemeColorOverride("font_color", Mid);
            }
            else
            {
                _explainStyle.BgColor = new Color(0.09f, 0.12f, 0.16f, 0.72f);
                _explainStyle.BorderColor = new Color(GoldDim, 0.45f);
                _explainLabel.AddThemeColorOverride("font_color", new Color(0.76f, 0.83f, 0.90f));
            }
            ResetSize();
        }
    }

    public static Color WinColor(double p) => p >= 0.6 ? Good : p >= 0.3 ? Mid : Bad;

    public void SetMetrics(double? pwin, double? value, double? hp, double? floors, double? ms)
    {
        bool zh = SpireAdvisor.Decisions.Labels.Chinese;
        _win.Text = pwin.HasValue ? (zh ? "胜率 " : "P(win) ") + (pwin.Value * 100).ToString("0.0") + "%" : (zh ? "胜率 —" : "P(win) —");
        _win.AddThemeColorOverride("font_color", pwin.HasValue ? WinColor(pwin.Value) : Muted);
        _value.Text = value.HasValue ? "V " + value.Value.ToString("0.000") : "";
        _hp.Visible = hp.HasValue;
        _hp.Text = hp.HasValue ? (zh ? "战后HP " : "HP after ") + (hp.Value * 100).ToString("0") + "%" : "";
        _floors.Text = floors.HasValue ? (zh ? "剩余 " : "floors ") + floors.Value.ToString("0.0") + (zh ? " 层" : "") : "";
        _latency.Text = ms.HasValue ? ms.Value.ToString("0") + " ms" : "";
    }

    /// <summary>The ranked rows, then the extra rows (end turn / potions outside the top N) under a small header.</summary>
    public void SetRows(IReadOnlyList<HudRow> rows, IReadOnlyList<HudRow> extra, string extraTitle, string footer)
    {
        System.Text.StringBuilder sb = new System.Text.StringBuilder();
        bool anyDetail = false;
        int n = 0;
        for (int i = 0; i < rows.Count && n < MaxRows; i++, n++)
        {
            Fill(_rowNodes[n], (i + 1).ToString(), rows[i]);
            sb.Append(rows[i].Text).Append('|').Append(rows[i].Detail?.Title ?? "").Append(';');
            if (!rows[i].Pending && !rows[i].Banned && rows[i].Detail != null)
            {
                anyDetail = true;
            }
        }
        for (int i = 0; i < extra.Count && n < MaxRows; i++, n++)
        {
            Fill(_rowNodes[n], "·", extra[i]);
            sb.Append(extra[i].Text).Append(';');
        }
        for (int i = n; i < MaxRows; i++)
        {
            _rowNodes[i].Root.Visible = false;
            _rowNodes[i].Detail = null;
            _rowNodes[i].InfoBtn.Visible = false;
        }
        bool zh = SpireAdvisor.Decisions.Labels.Chinese;
        _explainHint.Visible = anyDetail && _explainRow.Visible;
        if (_explainHint.Visible)
        {
            _explainHint.Text = zh ? "悬停 / 点?看思路" : "Hover / ? why";
        }
        string sig = sb.ToString();
        if (sig != _rowsSig)
        {
            _rowsSig = sig;
            HideDetailCard(unpin: true);
        }
        else if (_pinnedRow >= 0)
        {
            RefreshDetailCard();
        }
        else
        {
            RefreshRowHighlights();
        }
        _extraHeader.Visible = false;
        _ = extraTitle;
        _footer.Visible = Detailed && footer.Length > 0;
        _footer.Text = footer;
        ResetSize();
    }

    private void Fill(RowNodes r, string rank, HudRow row)
    {
        r.Root.Visible = true;
        r.IsBest = row.Best;
        r.Detail = (!row.Pending && !row.Banned) ? row.Detail : null;
        r.Rank.Text = row.Best ? "▶" : rank;
        r.Rank.AddThemeColorOverride("font_color", row.Best ? Gold : GoldDim);
        r.Text.Text = row.Text;
        r.Text.AddThemeColorOverride("font_color", (row.Banned || row.Pending) ? Muted : row.Best ? Gold : Cream);
        r.Style.BgColor = row.Best ? new Color(Gold, 0.13f) : new Color(0, 0, 0, 0);
        r.Style.BorderColor = new Color(0, 0, 0, 0);
        float w = row.Pending ? 0f : (float)Math.Clamp(row.Prob, 0, 1) * BarWidth * _scale;
        r.Fill.Size = new Vector2(Math.Max(w, (!row.Pending && row.Prob > 0) ? 2 * _scale : 0), 10 * _scale);
        r.Fill.Color = row.Best ? BarBest : BarFill;
        r.Pct.Text = row.Pending ? "…" : row.Banned ? "—" : (row.Prob * 100).ToString(row.Prob >= 0.995 ? "0" : row.Prob >= 0.1 ? "0.0" : "0.00") + "%";
        r.Pct.AddThemeColorOverride("font_color", row.Pending ? Muted : row.Best ? Gold : Cream);
        r.Delta.Visible = Detailed;
        r.Delta.Text = row.Pending ? "…" : row.Banned ? "ban" : "Δ" + row.DeltaLogit.ToString("0.00");
        r.InfoBtn.Visible = r.Detail != null;
        if (r.InfoBtn.Visible)
        {
            bool zh = SpireAdvisor.Decisions.Labels.Chinese;
            r.InfoBtn.Text = _pinnedRow == r.Index ? "×" : "?";
            r.InfoBtn.TooltipText = zh ? "点击固定/关闭此选项的完整思考卡片" : "Pin/unpin detailed thinking card";
        }
        bool hasReason = !row.Pending && !row.Banned && !string.IsNullOrEmpty(row.Reason);
        r.Reason.Visible = hasReason;
        if (hasReason)
        {
            r.Reason.Text = "  ↳ " + row.Reason;
            Color rc = row.Best
                ? new Color(0.95f, 0.88f, 0.68f)
                : row.RuleTop
                    ? Mid
                    : new Color(0.70f, 0.78f, 0.85f);
            r.Reason.AddThemeColorOverride("font_color", rc);
        }
    }

    public void ClearRows()
    {
        for (int i = 0; i < MaxRows; i++)
        {
            _rowNodes[i].Root.Visible = false;
            _rowNodes[i].Reason.Visible = false;
            _rowNodes[i].Detail = null;
            _rowNodes[i].InfoBtn.Visible = false;
        }
        _explainPanel.Visible = false;
        _premiseLabel.Visible = false;
        _premiseLabel.Text = "";
        _explainLabel.Text = "";
        _explainHint.Visible = false;
        _rowsSig = "";
        HideDetailCard(unpin: true);
        _extraHeader.Visible = false;
        _footer.Visible = false;
        ResetSize();
    }
}
