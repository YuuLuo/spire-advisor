using System;
using Godot;
using SpireAdvisor.Decisions;

namespace SpireAdvisor.Ui;

public sealed partial class Hud
{
    private Panel? _touchTitle;
    private Panel _touchBody = null!;
    private StyleBoxFlat _touchTitleIdle = null!, _touchTitlePressed = null!;
    private Label _touchBadge = null!;
    private Label _touchSummary = null!, _touchWin = null!, _touchFold = null!, _touchPageLabel = null!;
    private Button _touchRecall = null!, _touchDetail = null!, _touchSettings = null!, _touchHide = null!;
    private Button _touchPrev = null!, _touchNext = null!;
    private readonly Label[] _touchRows = new Label[MaxRows + 5];
    private readonly Button[] _touchQuick = new Button[3];
    private int _touchPage;
    private float _touchScale;
    private TouchHudLayout _touchLayout;

    private void BuildTouch(float scale, Vector2 position, Vector2 vp)
    {
        _touchScale = scale;
        _touchTitle = MakeTouchSurface(Control.MouseFilterEnum.Stop);
        _touchTitle.MouseDefaultCursorShape = Control.CursorShape.PointingHand;
        _touchTitle.GuiInput += OnTouchTitleInput;
        _touchTitleIdle = TouchHudTheme.SurfaceStyle(TouchHudTheme.Surface, TouchHudTheme.Border);
        _touchTitlePressed = TouchHudTheme.SurfaceStyle(TouchHudTheme.Press, TouchHudTheme.PressBorder);
        _touchTitle.AddThemeStyleboxOverride("panel", _touchTitleIdle);
        _touchBadge = MakeTouchLabel(_touchTitle, bold: true);
        _touchBadge.AddThemeColorOverride("font_color", TouchHudTheme.Mint);
        _touchBadge.HorizontalAlignment = HorizontalAlignment.Center;
        _touchSummary = MakeTouchLabel(_touchTitle, bold: true);
        _touchWin = MakeTouchLabel(_touchTitle, bold: true);
        _touchWin.HorizontalAlignment = HorizontalAlignment.Right;
        _touchFold = MakeTouchLabel(_touchTitle);
        _touchFold.HorizontalAlignment = HorizontalAlignment.Center;

        _touchBody = MakeTouchSurface(Control.MouseFilterEnum.Stop);
        _touchDetail = MakeTouchButton(_touchBody, "", ToggleDetail);
        _touchSettings = MakeTouchButton(_touchBody, "", () => OpenSettings?.Invoke());
        _touchHide = MakeTouchButton(_touchBody, "", Toggle);
        _touchPrev = MakeTouchButton(_touchBody, "◀", () => { _touchPage--; LayoutTouch(); });
        _touchNext = MakeTouchButton(_touchBody, "▶", () => { _touchPage++; LayoutTouch(); });
        _touchPageLabel = MakeTouchLabel(_touchBody);
        _touchPageLabel.HorizontalAlignment = HorizontalAlignment.Center;
        for (int i = 0; i < _touchRows.Length; i++) _touchRows[i] = MakeTouchLabel(_touchBody);
        for (int i = 0; i < _touchQuick.Length; i++)
        {
            int slot = i;
            _touchQuick[i] = MakeTouchButton(_touchBody, "", () => _actionHandlers[slot]?.Invoke());
        }
        _touchRecall = MakeTouchButton(_layer, "AI", Toggle);
        _touchRecall.AddThemeColorOverride("font_color", TouchHudTheme.Mint);
        _touchRecall.AddThemeStyleboxOverride("normal", TouchHudTheme.SurfaceStyle(TouchHudTheme.Surface, TouchHudTheme.Border));
        _touchRecall.AddThemeStyleboxOverride("hover", TouchHudTheme.SurfaceStyle(TouchHudTheme.Hover, TouchHudTheme.Mint));
        _touchRecall.AddThemeStyleboxOverride("pressed", TouchHudTheme.SurfaceStyle(TouchHudTheme.Press, TouchHudTheme.PressBorder));
        _touchRecall.TooltipText = Labels.Chinese ? "恢复建议栏" : "Show advisor";
        _touchTitle.Position = position.X < 0 ? new Vector2(vp.X * 0.24f, 24f) : position;
        LayoutTouch();
    }

    private Panel MakeTouchSurface(Control.MouseFilterEnum mouseFilter)
    {
        Panel panel = new() { MouseFilter = mouseFilter, ClipContents = true };
        StyleBoxFlat style = new() { BgColor = ThemePanelBg, BorderColor = new Color(ThemeAccent, 0.7f) };
        style.SetCornerRadiusAll(12);
        style.SetBorderWidthAll(2);
        panel.AddThemeStyleboxOverride("panel", style);
        _layer.AddChild(panel);
        return panel;
    }

    private Label MakeTouchLabel(Control parent, bool bold = false)
    {
        Label label = MakeLabel(parent, "", 24, Cream, bold);
        label.ClipText = true;
        label.TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis;
        return label;
    }

    private Button MakeTouchButton(Node parent, string text, Action action)
    {
        Button button = new() { Text = text, ClipText = true, TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis,
            FocusMode = Control.FocusModeEnum.None, MouseFilter = Control.MouseFilterEnum.Stop,
            MouseDefaultCursorShape = Control.CursorShape.PointingHand };
        if (BodyFont != null) button.AddThemeFontOverride("font", BodyFont);
        button.AddThemeColorOverride("font_color", Cream);
        foreach ((string key, float alpha) in new[] { ("normal", 0.18f), ("hover", 0.3f), ("pressed", 0.42f) })
        {
            StyleBoxFlat style = new() { BgColor = new Color(0.12f + alpha, 0.13f + alpha * 0.6f, 0.16f + alpha * 0.5f, 0.94f),
                BorderColor = new Color(ThemeAccent, alpha + 0.28f) };
            style.SetCornerRadiusAll(8);
            style.SetBorderWidthAll(1);
            style.SetContentMarginAll(0);
            button.AddThemeStyleboxOverride(key, style);
        }
        parent.AddChild(button);
        button.Pressed += action;
        GodotHudInput.BindNativeButton(button);
        return button;
    }

    private static void PlaceTouch(Control c, float x, float y, float width, float height, int font)
    {
        c.AddThemeFontSizeOverride("font_size", Math.Clamp(font, 8, Math.Max(8, (int)(height * 0.62f))));
        c.Position = new Vector2(x, y);
        c.Size = new Vector2(Math.Max(0, width), Math.Max(0, height));
    }

    private void LayoutTouch()
    {
        if (_touchTitle == null) return;
        Vector2 vp = GetViewportSize(_touchTitle);
        bool zh = Labels.Chinese;
        _touchBadge.Text = zh ? "触控" : "Touch";
        bool advice = _visibleRowCount > 0 && _rowNodes[0].Pct.Text != "…" && _rowNodes[0].Pct.Text != "—";
        _touchSummary.Text = advice ? "▸ " + _rowNodes[0].Text.Text : !string.IsNullOrEmpty(_status.Text)
            ? _status.Text : (zh ? "SpireAdvisor · 等待建议" : "SpireAdvisor · waiting for advice");
        _touchWin.Text = _lastPwin.HasValue ? _lastPwin.Value.ToString("P1") : "—";
        _touchWin.AddThemeColorOverride("font_color", _lastPwin.HasValue ? WinColor(_lastPwin.Value) : Muted);
        _touchFold.Text = Collapsed ? "▾" : "▴";
        _touchDetail.Text = Detailed ? (zh ? "简略" : "Compact") : (zh ? "详情" : "Details");
        _touchSettings.Text = zh ? "设置" : "Settings";
        _touchHide.Text = zh ? "隐藏" : "Hide";

        bool warning = _warningPanel.Visible;
        bool hasContext = Detailed && _context.Text.Length > 0;
        bool hasModel = Detailed && _model.Visible;
        bool hasFooter = Detailed && _footer.Text.Length > 0 && _visibleRowCount > 0;
        bool hasMetrics = Detailed && (_value.Text.Length + _hp.Text.Length + _floors.Text.Length + _latency.Text.Length > 0);
        int textItems = _visibleRowCount + (warning ? 1 : 0) + (hasContext ? 1 : 0) + (hasModel ? 1 : 0)
            + (hasFooter ? 1 : 0) + (hasMetrics ? 1 : 0);
        int quickCount = _actionBar.Visible ? Array.FindIndex(_actionBtns, b => !b.Visible) : 0;
        if (quickCount < 0) quickCount = _actionBtns.Length;
        // The optional server controls share one action-sized page; the rest are text-only rows.
        TouchHudLayout layout = _touchLayout = TouchHudLayout.Measure(vp.Y, _touchScale, textItems, quickCount > 0);
        bool expanded = Visible && !Collapsed;
        _touchTitle.Visible = Visible;
        _touchBody.Visible = expanded;
        _touchRecall.Visible = !Visible;
        float recallW = Math.Min(80, vp.X), recallH = Math.Min(64, vp.Y);
        PlaceTouch(_touchRecall, Math.Max(0, vp.X - recallW - 12), Math.Max(0, vp.Y - recallH - 12), recallW, recallH, 22);
        float width = Math.Min(740f * _touchScale, Math.Max(1, vp.X - 24));
        _touchTitle.Size = new Vector2(width, layout.TitleHeight);
        _touchTitle.Position = ClampTouchPosition(_touchTitle.Position, vp);
        int titleFont = Math.Max(26, (int)(28 * _touchScale)), rowFont = Math.Max(22, (int)(24 * _touchScale));
        float pad = Math.Min(12f, width * 0.025f);
        float pctWidth = Math.Min(width * 0.28f, titleFont * 4.3f), foldWidth = Math.Min(width * 0.12f, 52);
        int badgeFont = Math.Max(22, (int)(24 * _touchScale));
        float badgeWidth = Math.Min(width * 0.22f, badgeFont * 3.4f);
        PlaceTouch(_touchBadge, pad, 0, badgeWidth, layout.TitleHeight, badgeFont);
        PlaceTouch(_touchSummary, 2 * pad + badgeWidth, 0, width - 3 * pad - badgeWidth - pctWidth - foldWidth, layout.TitleHeight, titleFont);
        PlaceTouch(_touchWin, width - pctWidth - foldWidth - pad, 0, pctWidth, layout.TitleHeight, titleFont);
        PlaceTouch(_touchFold, width - foldWidth - pad, 0, foldWidth, layout.TitleHeight, titleFont);
        if (!expanded) return;

        int pages = layout.PageCount;
        int page = Math.Clamp(_touchPage, 0, pages - 1);
        bool quickPage = quickCount > 0 && page >= layout.TextPageCount;
        if (textItems + quickCount > 0) _touchPage = page;
        float bodyH = layout.ExpandedHeight - layout.TitleHeight;
        PositionTouchBody(vp.Y);
        _touchBody.Size = new Vector2(width, bodyH);
        float inner = width - 2 * pad;
        float cell = inner / 3;
        float gap = Math.Min(6, cell * 0.08f);
        PlaceTouch(_touchDetail, pad, 0, cell - gap, layout.ActionHeight, rowFont);
        PlaceTouch(_touchSettings, pad + cell, 0, cell - gap, layout.ActionHeight, rowFont);
        PlaceTouch(_touchHide, pad + 2 * cell, 0, cell, layout.ActionHeight, rowFont);
        float bottom = layout.ActionHeight;
        for (int i = 0; i < _touchRows.Length; i++) _touchRows[i].Visible = false;
        for (int i = 0; i < _touchQuick.Length; i++) _touchQuick[i].Visible = quickPage && i < quickCount;
        if (quickPage)
        {
            for (int i = 0; i < quickCount; i++)
            {
                _touchQuick[i].Text = _actionBtns[i].Text;
                PlaceTouch(_touchQuick[i], pad + (i * inner / quickCount), bottom, inner / quickCount, layout.QuickHeight, rowFont);
            }
        }
        else
        {
            int row = 0;
            int start = page * layout.RowsPerPage;
            void Add(string text, Color color)
            {
                int index = row++ - start;
                if (index < 0 || index >= layout.RowsPerPage) return;
                Label label = _touchRows[index];
                label.Text = text;
                label.AddThemeColorOverride("font_color", color);
                label.Visible = true;
                PlaceTouch(label, pad, bottom, inner, layout.RowHeight, rowFont);
                bottom += layout.RowHeight;
            }
            if (warning) Add(_warning.Text, _warningSevere ? Bad : Mid);
            for (int i = 0; i < _visibleRowCount; i++)
            {
                RowNodes r = _rowNodes[i];
                Add($"{r.Rank.Text}  {r.Pct.Text}   {r.Text.Text}" + (Detailed && r.Delta.Visible ? "   " + r.Delta.Text : ""),
                    r.Rank.Text == "▶" ? ThemeAccent : Cream);
            }
            if (hasContext) Add(_context.Text, ThemeAccent);
            if (hasMetrics) Add(string.Join("   ", _value.Text, _hp.Text, _floors.Text, _latency.Text), Muted);
            if (hasModel) Add(_model.Text, Muted);
            if (hasFooter) Add(_footer.Text, Muted);
        }
        bool paged = pages > 1;
        _touchPrev.Visible = _touchNext.Visible = _touchPageLabel.Visible = paged;
        if (paged)
        {
            _touchPrev.Disabled = page == 0;
            _touchNext.Disabled = page == pages - 1;
            _touchPageLabel.Text = $"{page + 1}/{pages}";
            bottom = bodyH - layout.PagerHeight;
            PlaceTouch(_touchPrev, pad, bottom, cell, layout.PagerHeight, rowFont);
            PlaceTouch(_touchPageLabel, pad + cell, bottom, cell, layout.PagerHeight, rowFont);
            PlaceTouch(_touchNext, pad + 2 * cell, bottom, cell, layout.PagerHeight, rowFont);
        }
    }

    private void PositionTouchBody(float height)
    {
        Vector2 p = _touchTitle!.Position;
        float offset = _touchLayout.ExpandedAbove(p.Y, height)
            ? _touchLayout.TitleHeight - _touchLayout.ExpandedHeight : _touchLayout.TitleHeight;
        _touchBody.Position = p + new Vector2(0, offset);
    }

    private Vector2 ClampTouchPosition(Vector2 pos, Vector2 vp)
    {
        Vector2 size = _touchTitle!.Size;
        return new Vector2(Math.Clamp(pos.X, 0, Math.Max(0, vp.X - size.X)),
            Math.Clamp(pos.Y, 0, Math.Max(0, vp.Y - size.Y)));
    }
}
