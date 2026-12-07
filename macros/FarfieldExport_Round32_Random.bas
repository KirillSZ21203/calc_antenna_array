Option Explicit

' Current geometry: 150 mm circular aperture, 32 single-mode ports.
' The farfield (f=10) monitor must exist BEFORE solving; frequency units: GHz.
' False: export existing individual port results without running the solver.
Const RUN_SOLVER As Boolean = False
Const PORT_COUNT As Long = 32
Const THETA_STEP As Double = 1
Const OUTPUT_ROOT As String = "C:\Users\kiril\OneDrive\Desktop\Student\Prog_diplom\Magister\calc_array\antarray\ml\fwm_exports\Farfield_Export_10GHz_32el_Random"
Dim operation As String

Sub Main()
    Dim fso As Object, manifest As Object
    Dim configId As String, root As String, folder As String, filename As String
    Dim treePath As String, failure As String, cuts As Variant
    Dim Port As Long, cut As Long, exported As Long, sampleCount As Long
    On Error GoTo Failed
    Set fso = CreateObject("Scripting.FileSystemObject")
    operation = "Input"
    configId = InputBox("Configuration ID (match the geometry TSV, e.g. round32_D150_seed01):", "32-element farfield export", "round32_D150_seed01")
    If configId = "" Then Exit Sub
    If Not ValidId(configId) Then Err.Raise 1001, , "Use only A-Z, a-z, 0-9, underscore and hyphen in ID."
    root = InputBox("Existing export folder:", "Output folder", OUTPUT_ROOT)
    If root = "" Then Exit Sub
    If Not fso.FolderExists(root) Then Err.Raise 1002, , "Folder does not exist: " & root
    cuts = Array(0, 45, 90)

    ' Do not mistake existing results for results of a new solve.
    ' This macro does NOT delete results.
    If RUN_SOLVER Then
        For Port = 1 To PORT_COUNT
            If ResultTree.DoesTreeItemExist(FarfieldItem(Port)) Then
                Err.Raise 1003, , "Existing port farfields found. Use a fresh project copy without results, or set RUN_SOLVER=False to export current results."
            End If
        Next Port
    End If

    folder = fso.BuildPath(root, configId & "_" & Format(Now, "yyyy-mm-dd_hh.nn.ss"))
    If fso.FolderExists(folder) Then Err.Raise 1004, , "Output run already exists: " & folder
    fso.CreateFolder folder
    Set manifest = fso.CreateTextFile(fso.BuildPath(folder, "manifest.txt"), False)
    manifest.WriteLine "status=started"
    manifest.WriteLine "configuration_id=" & configId
    manifest.WriteLine "geometry=current FWM project; ID supplied by user; no TSV imported by this macro"
    manifest.WriteLine "expected_geometry=round aperture 150 mm; 32 elements (verify in FWM)"
    manifest.WriteLine "frequency_GHz=10"
    manifest.WriteLine "quantity=Realized Gain; component=Abs; scale=dBi; no curve normalization"
    manifest.WriteLine "theta_requested_deg=-180..180; step=1; accepted_points=360 or 361; actual_grid_in_export_log"
    manifest.WriteLine "phi_deg=0,45,90"
    manifest.WriteLine "excitation=separate ports 1..32; mode=1 expected; loads retained from project"
    manifest.WriteLine "run_solver=" & CStr(RUN_SOLVER)
    manifest.Close
    LogLine folder, "START"

    If RUN_SOLVER Then
        operation = "Configure separate port excitations"
        ' Same All/All setup as in the existing two-port macro.
        Solver.SimultaneousExcitation "False"
        With FDSolver
            .ResetExcitationList
            .Stimulation "All", "All"
        End With
        operation = "FDSolver.Start"
        If Not FDSolver.Start Then Err.Raise 1005, , "Frequency domain solver failed or was cancelled."
    End If

    ' Start returns after solving. Check all port results before exporting.
    operation = "Check all 32 farfield results"
    For Port = 1 To PORT_COUNT
        If Not ResultTree.DoesTreeItemExist(FarfieldItem(Port)) Then
            Err.Raise 1006, , "Missing result: " & FarfieldItem(Port) & ". Check monitor name and separate port excitations."
        End If
    Next Port

    For Port = 1 To PORT_COUNT
        For cut = LBound(cuts) To UBound(cuts)
            filename = fso.BuildPath(folder, configId & "_port" & Format(Port, "00") & "_phi" & Format(cuts(cut), "000") & ".txt")
            operation = "Plot port " & CStr(Port) & ", phi=" & CStr(cuts(cut))
            treePath = FarfieldItem(Port)
            If Not SelectTreeItem(treePath & "\Abs") Then
                If Not SelectTreeItem(treePath) Then Err.Raise 1007, , "Cannot select: " & treePath
            End If
            With FarfieldPlot
                .SetPlotMode "Realized Gain"
                .SetScaleLinear "False"
                .SetLogNorm "0"
                .SetMaxReferenceMode "abs"
                .SetCoordinateSystemType "spherical"
                .SetAxesType "user"
                .Phistart "1", "0", "0"
                .Thetastart "0", "0", "1"
                .PlotType "cartesian"
                .Vary "angle1"
                .Phi CDbl(cuts(cut))
                .ThetaStep THETA_STEP
                .SetTheta360 "True"
                .SymmetricRange "True"
                .SetPlotRangeOnly "True"
                .SetThetaStart "-180"
                .SetThetaEnd "180"
                .Plot
            End With
            operation = "ASCII export: " & filename
            If fso.FileExists(filename) Then Err.Raise 1008, , "Refusing to overwrite: " & filename
            With ASCIIExport
                .Reset
                .FileName filename
                .Execute
            End With
            operation = "Verify theta grid: " & filename
            sampleCount = CheckThetaGrid(filename)
            exported = exported + 1
            LogLine folder, "OK " & filename & "; points=" & CStr(sampleCount) & "; theta_first=-180; theta_last=" & CStr(-180 + (sampleCount - 1) * THETA_STEP)
            ReportInformationToWindow "Farfield exports: " & CStr(exported) & "/96"
        Next cut
    Next Port
    LogLine folder, "DONE: 96 exports; theta grids verified."
    Set manifest = fso.OpenTextFile(fso.BuildPath(folder, "manifest.txt"), 8)
    manifest.WriteLine "status=complete"
    manifest.Close
    MsgBox "Export complete: 96 TXT files." & vbCrLf & folder, vbInformation
    Exit Sub
Failed:
    failure = "Error " & CStr(Err.Number) & ": " & Err.Description & vbCrLf & "Stage: " & operation
    On Error Resume Next
    If Not manifest Is Nothing Then manifest.Close
    If folder <> "" Then LogLine folder, "FAILED: " & failure
    MsgBox failure & vbCrLf & "Verified exports: " & CStr(exported), vbCritical
End Sub

Function FarfieldItem(ByVal Port As Long) As String
    ' FarfieldItem = "Farfields\farfield (f=10) [" & CStr(Port) & "]"
    FarfieldItem = "Farfields\Farfield (PAA_FA_FREQ) [" & CStr(Port) & "]"
End Function

Function ValidId(ByVal value As String) As Boolean
    Dim i As Long, ch As String
    For i = 1 To Len(value)
        ch = Mid(value, i, 1)
        If InStr("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-", ch) = 0 Then Exit Function
    Next i
    ValidId = (Len(value) > 0)
End Function

' Validate exported data rows, not just plot settings.
' The first column of the standard Cartesian export must contain theta.
Function CheckThetaGrid(ByVal filename As String) As Long
    Dim fso As Object, stream As Object, line As String, tokens As Variant
    Dim count As Long, angle As Double, expected As Double
    Set fso = CreateObject("Scripting.FileSystemObject")
    If Not fso.FileExists(filename) Then Err.Raise 1010, , "Export file missing."
    Set stream = fso.OpenTextFile(filename, 1)
    Do Until stream.AtEndOfStream
        line = Trim(Replace(stream.ReadLine, vbTab, " "))
        Do While InStr(line, "  ") > 0
            line = Replace(line, "  ", " ")
        Loop
        If Len(line) > 0 Then
            tokens = Split(line, " ")
            If IsNumeric(Replace(tokens(0), ".", Mid(Format(0, "0.0"), 2, 1))) Then
                angle = Val(Replace(tokens(0), ",", "."))
                expected = -180 + count * THETA_STEP
                If Abs(angle - expected) > 0.000001 Or UBound(tokens) < 1 Then
                    stream.Close
                    Err.Raise 1011, , "Unexpected theta grid or ASCII layout. Expected theta=" & CStr(expected) & ". Inspect this file and FWM plot settings; file retained for diagnosis."
                End If
                count = count + 1
            End If
        End If
    Loop
    stream.Close
    ' FWM may omit +180, the duplicate endpoint of the full angular cut.
    ' Keep the original samples; do not append a synthetic endpoint.
    If count <> 360 And count <> 361 Then Err.Raise 1012, , "Expected 360 or 361 theta samples; found " & CStr(count) & ". Export retained; run stopped."
    CheckThetaGrid = count
End Function

Sub LogLine(ByVal folder As String, ByVal message As String)
    Dim fso As Object, stream As Object
    Set fso = CreateObject("Scripting.FileSystemObject")
    Set stream = fso.OpenTextFile(fso.BuildPath(folder, "export.log"), 8, True)
    stream.WriteLine Format(Now, "yyyy-mm-dd hh:nn:ss") & " | " & message
    stream.Close
End Sub
