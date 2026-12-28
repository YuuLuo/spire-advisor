using System;
using System.Collections.Generic;
using System.Linq;

namespace SpireAdvisor.Ui;

public readonly struct ModelOption
{
    public readonly string Id;
    public readonly string File;
    public readonly string Character;
    public readonly bool Active;
    public readonly bool Failed;
    public readonly bool IsDread;

    public ModelOption(string file, string character, bool active, bool failed, string? id = null, bool isDread = false)
    {
        Id = string.IsNullOrEmpty(id) ? file : id;
        File = file;
        Character = character;
        Active = active;
        Failed = failed;
        IsDread = isDread;
    }
}

internal enum ModelFit { Unfiltered, Match, OtherRole, UnknownRole }

internal readonly record struct ModelPresentation(ModelOption Option, ModelFit Fit)
{
    public bool Selectable => Fit is ModelFit.Unfiltered or ModelFit.Match;
}

/// <summary>Character gate for the solo model picker. Standard/Dread variants retain their existing advisory semantics.</summary>
internal static class ModelCompatibility
{
    public static ModelFit Classify(string? runRole, string? modelRole)
    {
        if (string.IsNullOrWhiteSpace(runRole)) return ModelFit.Unfiltered;
        if (string.IsNullOrWhiteSpace(modelRole)) return ModelFit.UnknownRole;
        return string.Equals(runRole.Trim(), modelRole.Trim(), StringComparison.OrdinalIgnoreCase) ? ModelFit.Match : ModelFit.OtherRole;
    }

    public static ModelPresentation[] Present(IReadOnlyList<ModelOption> models, string? runRole) => models
        .Select(model => new ModelPresentation(model, Classify(runRole, model.Character)))
        .OrderBy(model => !model.Selectable)
        .ToArray();
}
