Option Explicit

' CST Studio Suite: run as a Control Macro in the solved 3D project.
' The selected TSV must match the geometry and port numbering in CST.
Private Const DEFAULT_TSV As String = "antarray\ml\round32\round32_tsv_files\round32_D150_seed01_2026-09-20_11.01.02.tsv"
Private Const MONITOR_NAME As String = "Farfield (PAA_FA_FREQ)"
Private Const PORT_COUNT As Long = 32
Private Const FREQ_HZ As Double = 10000000000#
Private Const LIGHT_SPEED As Double = 299792458#
Private Const PI As Double = 3.14159265358979

Sub Main()
    Dim fso As Object, matcher As Object, matches As Object
    Dim tsv As String, configId As String, outputDir As String, stamp As String
    Dim baseItem As String, item As String, label As String, filename As String
    Dim stage As String, message As String, portNo As Long, exported As Long
    Dim theta As Double, phi As Double, angle As Double, i As Long
    Dim directions As Variant, pair As Variant
    Dim x(1 To PORT_COUNT) As Double, y(1 To PORT_COUNT) As Double

    ' Each pair is (theta_0, phi_0), degrees. Add pairs to the list as needed.
    directions = Array(Array(0#, 0#), Array(0#, 45#), Array(0#, 90#), Array(45#, 0#), Array(45#, 45#), Array(45#, 90#))

    On Error GoTo Failed
    stage = "Read geometry TSV"
    Set fso = CreateObject("Scripting.FileSystemObject")
    tsv = Trim$(InputBox("TSV matching this solved CST project (Element = CST port):", _
                       "Combine farfields at 10 GHz", DEFAULT_TSV))
    If tsv = "" Then Exit Sub
    If Not fso.FileExists(tsv) Then Err.Raise 1101, , "TSV not found: " & tsv
    Set matcher = CreateObject("VBScript.RegExp")
    matcher.Pattern = "^(round32_D150_seed[0-9]+)_[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{2}\.[0-9]{2}\.[0-9]{2}\.tsv$"
    Set matches = matcher.Execute(fso.GetFileName(tsv))
    If matches.Count <> 1 Then Err.Raise 1102, , "Unexpected round32 TSV filename: " & tsv
    configId = matches(0).SubMatches(0)
    ReadGeometry tsv, x, y, fso

    stage = "Check stored port farfields"
    baseItem = "Farfields\" & MONITOR_NAME
    For portNo = 1 To PORT_COUNT
        item = baseItem & " [" & CStr(portNo) & "]"
        If Not ResultTree.DoesTreeItemExist(item) Then Err.Raise 1103, , "Missing port farfield: " & item
    Next portNo

    stage = "Prepare export folder"
    ' From ml/round32/round32_tsv_files to ml/fwm_exports.
    outputDir = fso.GetParentFolderName(fso.GetParentFolderName(fso.GetParentFolderName(fso.GetAbsolutePathName(tsv))))
    outputDir = fso.BuildPath(outputDir, "fwm_exports\Farfield_Export_10GHz_32el_Random\3D_Patterns")
    If Not fso.FolderExists(outputDir) Then fso.CreateFolder outputDir
    stamp = Format$(Now, "yyyy-mm-dd_hh.nn.ss")

    For i = LBound(directions) To UBound(directions)
        pair = directions(i)
        theta = CDbl(pair(0))
        phi = CDbl(pair(1))
        stage = "Check steering direction"
        If theta < 0 Or theta > 90 Or phi < 0 Or phi >= 360 Then
            Err.Raise 1104, , "Use theta_0 from 0 to 90 and phi_0 from 0 to less than 360 degrees."
        End If
        label = configId & "_theta_" & AngleText(theta) & "_phi_" & AngleText(phi) & "_" & stamp
        filename = fso.BuildPath(outputDir, configId & "_" & stamp & "_scan_theta" & AngleText(theta) & "_phi" & AngleText(phi) & ".txt")
        item = baseItem & " [" & label & "]"
        If fso.FileExists(filename) Then Err.Raise 1105, , "Output already exists: " & filename
        If ResultTree.DoesTreeItemExist(item) Then Err.Raise 1106, , "Result already exists: " & item

        stage = "Combine Results: " & label
        With CombineResults
            .Reset
            .SetMonitorType "frequency"
            .EnableAutomaticLabeling False
            .SetLabel label
            .SetNone
            .ClearFilters
            .AddFilter MONITOR_NAME
            For portNo = 1 To PORT_COUNT
                ' Same phase convention as PhaseCalculator in antarray/arrayfactor.py.
                angle = -360# * FREQ_HZ / LIGHT_SPEED * Sin(theta * PI / 180#) * _
                        (x(portNo) * Cos(phi * PI / 180#) + y(portNo) * Sin(phi * PI / 180#))
                .SetExcitationValues "port", CStr(portNo), 1, 1#, angle
            Next portNo
            .Run
        End With

        stage = "Select combined farfield: " & item
        If Not SelectTreeItem(item & "\Abs") Then
            If Not SelectTreeItem(item) Then Err.Raise 1107, , "Combined result not found: " & item
        End If
        stage = "Export 3D Directivity: " & filename
        FarfieldArray.UseArray False
        ExportDirectivity filename, fso
        exported = exported + 1
        ReportInformationToWindow filename
    Next i
    MsgBox CStr(exported) & " combined farfield TXT file(s) saved to:" & vbCrLf & outputDir, vbInformation
    Exit Sub
Failed:
    message = Err.Description
    MsgBox stage & vbCrLf & message & vbCrLf & "Files exported: " & CStr(exported), vbCritical
End Sub

Private Sub ReadGeometry(ByVal filename As String, ByRef x() As Double, ByRef y() As Double, ByVal fso As Object)
    Dim stream As Object, line As String, fields As Variant, seen(1 To PORT_COUNT) As Boolean
    Dim id As Double, portNo As Long, count As Long, hasMeters As Boolean, hasFrequency As Boolean
    Dim errorNumber As Long, errorText As String
    On Error GoTo Failed
    Set stream = fso.OpenTextFile(filename, 1)
    Do Until stream.AtEndOfStream
        line = Trim$(stream.ReadLine)
        If LCase$(line) = "# unit: meters" Then hasMeters = True
        If LCase$(Left$(line, 19)) = "# design frequency:" Then
            hasFrequency = (LCase$(Right$(line, 3)) = " hz" And Val(Mid$(line, 20)) = FREQ_HZ)
        End If
        If Len(line) > 0 And Left$(line, 1) <> "#" Then
            fields = Split(line, vbTab)
            If UBound(fields) <> 8 Then Err.Raise 1110, , "Expected nine TSV columns."
            id = ReadNumber(fields(0))
            If id < 1 Or id > PORT_COUNT Or id <> Fix(id) Then Err.Raise 1111, , "Expected Element IDs 1..32."
            portNo = CLng(id)
            If seen(portNo) Then Err.Raise 1112, , "Duplicate Element ID: " & CStr(portNo)
            x(portNo) = ReadNumber(fields(1))
            y(portNo) = ReadNumber(fields(2))
            If Abs(ReadNumber(fields(3))) > 0.000000001 Then Err.Raise 1113, , "Expected a planar array at z=0."
            If Sqr(x(portNo) ^ 2 + y(portNo) ^ 2) > 0.075000001 Then Err.Raise 1114, , "Element outside D150 aperture."
            seen(portNo) = True
            count = count + 1
        End If
    Loop
    stream.Close
    If Not hasMeters Or Not hasFrequency Or count <> PORT_COUNT Then
        Err.Raise 1115, , "Expected a 10 GHz geometry TSV in meters with 32 element rows."
    End If
    Exit Sub
Failed:
    errorNumber = Err.Number
    errorText = Err.Description
    On Error Resume Next
    If Not stream Is Nothing Then stream.Close
    On Error GoTo 0
    Err.Raise errorNumber, , errorText
End Sub

Private Function ReadNumber(ByVal value As String) As Double
    Dim separator As String
    separator = Mid$(Format$(0.5, "0.0"), 2, 1)
    value = Replace(Trim$(value), ".", separator)
    If Not IsNumeric(value) Then Err.Raise 1116, , "Invalid TSV number: " & value
    ReadNumber = CDbl(value)
End Function

Private Function AngleText(ByVal value As Double) As String
    AngleText = Replace(Trim$(Str$(value)), ",", ".")
End Function

' Use the native full spherical grid. In 3D, SetTheta360 can halve the phi range.
' Convert the front hemisphere to the project's signed-theta grid after export.
Private Sub ExportDirectivity(ByVal filename As String, ByVal fso As Object)
    Dim rawFile As String, tempFile As String, folder As String
    Dim source As Object, output As Object, cells As Variant, grid(0 To 90, 0 To 359) As String
    Dim row As String, heading As String, divider As String, payload As String
    Dim t As Long, p As Long, srcT As Long, srcP As Long, i As Long
    Dim td As Double, pd As Double, failure As String

    On Error GoTo Failed
    If fso.FileExists(filename) Then Err.Raise 1120, , "Output already exists: " & filename
    folder = fso.GetParentFolderName(filename)
    rawFile = fso.BuildPath(folder, fso.GetTempName & ".cst-raw.txt")
    tempFile = fso.BuildPath(folder, fso.GetTempName)
    With FarfieldPlot
        .Reset
        .SetPlotMode "Directivity"
        .SetScaleLinear False
        .SetLogNorm "0"
        .SetMaxReferenceMode "abs"
        .SetCoordinateSystemType "spherical"
        .SetAxesType "user"
        .Phistart 1#, 0#, 0#
        .Thetastart 0#, 0#, 1#
        .PlotType "3d"
        .SetTheta360 False
        .SymmetricRange False
        .SetPlotRangeOnly False
        .SetLockSteps True
        .Step 1#
        .Step2 1#
        .Plot
    End With
    With ASCIIExport
        .Reset
        .FileName rawFile
        .Execute
    End With

    Set source = fso.OpenTextFile(rawFile, 1)
    heading = source.ReadLine
    divider = source.ReadLine
    If InStr(LCase$(heading), "abs(dir.)") = 0 Then
        Err.Raise 1121, , "Expected CST Directivity columns in the ASCII export."
    End If
    Do Until source.AtEndOfStream
        row = Trim$(Replace(source.ReadLine, vbTab, " "))
        Do While InStr(row, "  ") > 0
            row = Replace(row, "  ", " ")
        Loop
        If row <> "" Then
            cells = Split(row, " ")
            If UBound(cells) <> 7 Then Err.Raise 1122, , "Expected eight CST farfield columns."
            td = Val(cells(0))
            pd = Val(cells(1))
            If td <> Fix(td) Or pd <> Fix(pd) Or td < 0 Or td > 180 Or pd < 0 Or pd > 360 Then
                Err.Raise 1123, , "Unexpected spherical grid in native CST export: " & row
            End If
            If td <= 90 And pd < 360 Then
                grid(CLng(td), CLng(pd)) = Join(cells, " ")
            End If
        End If
    Loop
    source.Close

    Set output = fso.CreateTextFile(tempFile, False)
    output.WriteLine heading
    output.WriteLine divider
    For p = -180 To 180
        For t = -90 To 90
            srcT = Abs(t)
            srcP = (p + 360) Mod 360
            If t < 0 Then srcP = (srcP + 180) Mod 360
            payload = grid(srcT, srcP)
            If payload = "" Then
                Err.Raise 1124, , "Missing native CST sample at theta=" & srcT & ", phi=" & srcP
            End If
            cells = Split(payload, " ")
            cells(0) = CStr(t)
            cells(1) = CStr(p)
            If t < 0 Then
                ' Under (-theta, phi) = (theta, phi+180), both tangent basis vectors reverse.
                For i = 4 To 6 Step 2
                    pd = Val(cells(i)) + 180#
                    pd = pd - 360# * Int(pd / 360#)
                    cells(i) = Trim$(Str$(pd))
                Next i
            End If
            output.WriteLine Join(cells, " ")
        Next t
    Next p
    output.Close
    fso.MoveFile tempFile, filename
    fso.DeleteFile rawFile
    Exit Sub
Failed:
    failure = Err.Description
    On Error Resume Next
    If Not source Is Nothing Then source.Close
    If Not output Is Nothing Then output.Close
    If tempFile <> "" Then
        If fso.FileExists(tempFile) Then fso.DeleteFile tempFile
    End If
    If rawFile <> "" Then
        If fso.FileExists(rawFile) Then failure = failure & vbCrLf & "Raw CST export: " & rawFile
    End If
    On Error GoTo 0
    Err.Raise 1125, , failure
End Sub
