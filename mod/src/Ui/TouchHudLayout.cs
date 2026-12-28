using System;

namespace SpireAdvisor.Ui;

/// <summary>Budget first, then allocate rows. On very small viewports shrink controls rather than breaking the cap.</summary>
internal readonly record struct TouchHudLayout(float TitleHeight, float ActionHeight, float PagerHeight,
    float RowHeight, float QuickHeight, int RowsPerPage, int TextPageCount, int PageCount, float ExpandedHeight)
{
    public static TouchHudLayout Measure(float viewportHeight, float scale, int items, bool quick = false)
    {
        float cap = viewportHeight * 0.35f;
        float title = 96 * scale, actions = Math.Max(80, 88 * Math.Min(1.2f, scale));
        float pager = Math.Max(80, 84 * Math.Min(1.1f, scale)), row = Math.Max(38, 42 * Math.Min(1.1f, scale));
        float quickHeight = quick ? 80f : 0;
        float shrink = Math.Min(1, cap / (title + actions + (items > 0 ? pager : 0) + Math.Max(row, quickHeight)));
        title *= shrink;
        actions *= shrink;
        pager *= shrink;
        row *= shrink;
        quickHeight *= shrink;
        float available = cap - title - actions;
        if ((!quick || items == 0) && items * row <= available) pager = 0;
        int perPage = Math.Max(1, (int)((available - pager + 0.001f) / row));
        int textPages = (items + perPage - 1) / perPage;
        int pages = Math.Max(1, textPages + (quick ? 1 : 0));
        float expanded = Math.Min(cap, title + actions + pager + Math.Max(quickHeight, Math.Min(items, perPage) * row));
        return new(title, actions, pager, row, quickHeight, perPage, textPages, pages, expanded);
    }

    public bool ExpandedAbove(float y, float viewportHeight) => y + ExpandedHeight > viewportHeight
        && y >= ExpandedHeight - TitleHeight;
}
