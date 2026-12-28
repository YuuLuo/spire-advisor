using Godot;

namespace SpireAdvisor.Ui;

internal static class TouchHudTheme
{
    public static readonly Color Surface = new("#0F3D3EEB");
    public static readonly Color Hover = new("#134E4AF2");
    public static readonly Color Border = new("#2DD4BF");
    public static readonly Color Mint = new("#5EEAD4");
    public static readonly Color Press = new("#1D6F6AF5");
    public static readonly Color PressBorder = new("#99F6E4");

    public static StyleBoxFlat SurfaceStyle(Color bg, Color border, int radius = 12)
    {
        StyleBoxFlat style = new() { BgColor = bg, BorderColor = border };
        style.SetCornerRadiusAll(radius);
        style.SetBorderWidthAll(3);
        style.SetContentMarginAll(0);
        return style;
    }
}
