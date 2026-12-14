// Saudi Higher Education Market Intelligence
// Website source after deployment. For private testing replace Web.Contents(...) with File.Contents("C:\Data\metrics.json").
let
    Source = Json.Document(Web.Contents("https://alsahfiza.github.io", [RelativePath="assets/bi/metrics.json"])),
    Project = Record.Field(Source, "saudi-market"),
    Series = Table.FromRecords(Project[series]),
    Items = Table.ExpandListColumn(Series, "points"),
    Expanded = Table.ExpandRecordColumn(Items, "points", {"category","value"}, {"Category","Amount"}),
    Typed = Table.TransformColumnTypes(Expanded, {{"metric", type text}, {"unit", type text}, {"Category", type text}, {"Amount", type number}}, "en-US"),
    Labeled = Table.AddColumn(Typed, "Project", each Project[title], type text),
    Output = Table.AddColumn(Labeled, "Scope", each Project[context], type text)
in
    Output
