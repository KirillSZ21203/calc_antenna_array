Option Explicit

' Rectangular aperture: two elements, separate excitations of ports 1 and 2.
' Project units: mm, GHz. Monitor: farfield (f=10).
' x1: first element center measured from the left edge; x_el: edge-to-edge gap.
' Run in a project copy: DeleteResults removes previous simulation results.
' Check the theta range, Abs component and dBi scale in Farfield Plot first.
' The project theta range is retained; the macro performs no normalization.
Const EDGE_MARGIN As Double = 0.5
Const MIN_GAP As Double = 1
Const EPS As Double = 0.000000001
Dim currentOperation As String

Sub Main
    ParametricFarfieldExport
End Sub

Sub ParametricFarfieldExport()
    Dim x1_min As Double, x1_max As Double, x1_step As Double
    Dim x_el_min As Double, x_el_max As Double, x_el_step As Double
    Dim theta_step As Double, phi_min As Double, phi_max As Double, phi_step As Double
    Dim apertureWidth As Double, elementWidth As Double
    Dim x1 As Double, x_el As Double, phi_cut As Double
    Dim ix As Long, ig As Long, ip As Long, portNumber As Long
    Dim n_x1 As Long, n_gap As Long, n_phi As Long
    Dim totalSimulations As Long, currentSim As Long, exported As Long, skipped As Long
    Dim existingGeometries As Long, existingFiles As Long, missingFiles As Long
    Dim dlgResult As String, params() As String
    Dim filename As String, outputPath As String, logFile As String
    Dim failure As String, progressMsg As String
    Dim startTime As Date
    Dim fso As Object

    On Error GoTo ERR_HANDLER
    currentOperation = "Read parameters and check export files"

    ' === Parameter input: comma-separated values, dot as decimal separator ===
    ' Keep the requested sweep; existing exports are reused without overwriting.
    dlgResult = InputBox("x1_min, x1_max, x1_step, x_el_min, x_el_max, x_el_step, theta_step, phi_min, phi_max, phi_step" & _
                         vbCrLf & "Decimal separator: dot. Geometry: mm; angles: deg.", _
                         "Parameters", "9,73,1,1,74,1,1,0,90,45")
    If dlgResult = "" Then Exit Sub
    params = Split(dlgResult, ",")
    If UBound(params) <> 9 Then Err.Raise 1000, , "Expected exactly 10 parameters."

    x1_min = ParseNumber(params(0))
    x1_max = ParseNumber(params(1))
    x1_step = ParseNumber(params(2))
    x_el_min = ParseNumber(params(3))
    x_el_max = ParseNumber(params(4))
    x_el_step = ParseNumber(params(5))
    theta_step = ParseNumber(params(6))
    phi_min = ParseNumber(params(7))
    phi_max = ParseNumber(params(8))
    phi_step = ParseNumber(params(9))

    n_x1 = GridCount(x1_min, x1_max, x1_step)
    n_gap = GridCount(x_el_min, x_el_max, x_el_step)
    n_phi = GridCount(phi_min, phi_max, phi_step)
    If theta_step <= 0 Or theta_step > 180 Then Err.Raise 1000, , "Invalid theta_step."
    If phi_min < 0 Or phi_max >= 360 Then Err.Raise 1000, , "phi must be in [0, 360)."
    If phi_min <> Int(phi_min) Or phi_max <> Int(phi_max) Or phi_step <> Int(phi_step) Then
        Err.Raise 1000, , "Use integer phi cuts and step for the 000 filename format."
    End If
    If EDGE_MARGIN < 0 Or MIN_GAP <= 0 Then Err.Raise 1000, , "Invalid margin or minimum gap."
    apertureWidth = RestoreDoubleParameter("A")
    elementWidth = RestoreDoubleParameter("a_el")
    If apertureWidth <= 0 Or elementWidth <= 0 Then Err.Raise 1000, , "Invalid A or a_el."

    ' === Output folder for TXT files and a separate log ===
    outputPath = "C:\Users\kiril\OneDrive\Desktop\Student\Prog_diplom\Magister\calc_array\antarray\ml\fwm_exports\Farfield_Export_10GHz_2el\"
    Set fso = CreateObject("Scripting.FileSystemObject")
    If Not fso.FolderExists(outputPath) Then fso.CreateFolder outputPath
    logFile = outputPath & "farfield_export.log"

    ' === Count valid pairs and existing exports before changing the model ===
    For ix = 0 To n_x1 - 1
        x1 = Round(x1_min + ix * x1_step, 6)
        For ig = 0 To n_gap - 1
            x_el = Round(x_el_min + ig * x_el_step, 6)
            If GeometryFits(x1, x_el, apertureWidth, elementWidth) Then
                totalSimulations = totalSimulations + 1
                missingFiles = CountMissingExports(outputPath, x1, x_el, phi_min, phi_step, n_phi)
                existingFiles = existingFiles + n_phi * 2 - missingFiles
                If missingFiles = 0 Then existingGeometries = existingGeometries + 1
            Else
                skipped = skipped + 1
            End If
        Next ig
    Next ix
    If totalSimulations = 0 Then Err.Raise 1000, , "No admissible geometries in the requested grid."

    startTime = Now
    WriteLog logFile, "=== START === Input: " & dlgResult
    WriteLog logFile, "A=" & CoordinateText(apertureWidth) & "; a_el=" & CoordinateText(elementWidth) & _
                     "; edge_margin=" & CoordinateText(EDGE_MARGIN) & "; min_gap=" & CoordinateText(MIN_GAP)
    WriteLog logFile, "Geometries=" & CStr(totalSimulations) & "; skipped=" & CStr(skipped) & _
                     "; files=" & CStr(CDbl(totalSimulations) * n_phi * 2) & "; 10 GHz; Realized Gain; ports 1,2."
    WriteLog logFile, "Existing geometries=" & CStr(existingGeometries) & "; existing files=" & CStr(existingFiles)
    If existingGeometries = totalSimulations Then
        WriteLog logFile, "=== DONE === All requested exports already exist; solver not started."
        MsgBox "All requested exports already exist. No calculations needed." & vbCrLf & outputPath, vbInformation
        Exit Sub
    End If

    ' === Main loop over geometries ===
    For ix = 0 To n_x1 - 1
        x1 = Round(x1_min + ix * x1_step, 6)
        For ig = 0 To n_gap - 1
            x_el = Round(x_el_min + ig * x_el_step, 6)
            If GeometryFits(x1, x_el, apertureWidth, elementWidth) Then
                ' Recheck before rebuilding or deleting results. A partial set still needs a solve.
                missingFiles = CountMissingExports(outputPath, x1, x_el, phi_min, phi_step, n_phi)
                If missingFiles = 0 Then
                    WriteLog logFile, "Skip geometry (all exports exist): x1=" & CoordinateText(x1) & _
                                     "; x_el=" & CoordinateText(x_el)
                Else
                    WriteLog logFile, "Run: x1=" & CoordinateText(x1) & "; x_el=" & CoordinateText(x_el)
                    RebuildOnParametricChange False, False
                    StoreParameter "x1", CoordinateText(x1)
                    StoreParameter "x_el", CoordinateText(x_el)
                    currentOperation = "Rebuild: x1=" & CoordinateText(x1) & "; x_el=" & CoordinateText(x_el)
                    Rebuild
                    currentOperation = "Delete previous FWM results"
                    DeleteResults

                    ' Separate port excitations, as in the original for_2x1 project.
                    ' Keep the remaining solver settings and port loads unchanged.
                    currentOperation = "FDSolver.Start: x1=" & CoordinateText(x1) & "; x_el=" & CoordinateText(x_el)
                    With FDSolver
                        .Stimulation "All", "All"
                        .ResetExcitationList
                        .Start
                    End With
                    currentOperation = "Wait for farfields [1] and [2]"
                    WaitForFarfields

                    ' === Separate TXT file for each cut and excited port ===
                    For ip = 0 To n_phi - 1
                        phi_cut = phi_min + ip * phi_step
                        For portNumber = 1 To 2
                            filename = outputPath & ExportName(x1, x_el, phi_cut, portNumber)
                            If ExportRealizedGain(filename, portNumber, theta_step, phi_cut) Then
                                exported = exported + 1
                                WriteLog logFile, "Exported: " & filename
                            Else
                                WriteLog logFile, "Skip file (already exists): " & filename
                            End If
                        Next portNumber
                    Next ip
                End If

                currentSim = currentSim + 1
                progressMsg = "Progress: " & Format(CDbl(currentSim) / totalSimulations * 100, "0.0") & _
                              "% (" & CStr(currentSim) & "/" & CStr(totalSimulations) & "); files=" & CStr(exported)
                ReportInformationToWindow progressMsg
                WriteLog logFile, progressMsg
            End If
        Next ig
    Next ix

    WriteLog logFile, "=== DONE === Files: " & CStr(exported) & _
                     "; time: " & Format(DateDiff("s", startTime, Now) / 60, "0.0") & " min"
    MsgBox "Ready! Geometries: " & CStr(currentSim) & "; files: " & CStr(exported) & _
           vbCrLf & outputPath, vbInformation
    Exit Sub

ERR_HANDLER:
    failure = "Error " & CStr(Err.Number) & ": " & Err.Description & vbCrLf & _
              "Stage: " & currentOperation
    ' Write errors only to the log, never to FWM result TXT files.
    On Error Resume Next
    If logFile <> "" Then WriteLog logFile, "ERROR: " & failure
    On Error GoTo 0
    MsgBox "Export stopped. Completed geometries: " & CStr(currentSim) & _
           "; files: " & CStr(exported) & vbCrLf & failure, vbCritical
End Sub

' Presence-based resume: all requested cuts of BOTH ports must exist to skip a solve.
' File contents are not validated; use a separate folder for different export settings.
Function CountMissingExports(outputPath As String, x1 As Double, gap As Double, _
                             phi_min As Double, phi_step As Double, n_phi As Long) As Long
    Dim fso As Object, ip As Long, portNumber As Long
    Dim phi_cut As Double, filename As String
    Set fso = CreateObject("Scripting.FileSystemObject")
    For ip = 0 To n_phi - 1
        phi_cut = phi_min + ip * phi_step
        For portNumber = 1 To 2
            filename = outputPath & ExportName(x1, gap, phi_cut, portNumber)
            If Not fso.FileExists(filename) Then CountMissingExports = CountMissingExports + 1
        Next portNumber
    Next ip
End Function

' =========================
' Geometry constraints: both elements inside the aperture, gap at least MIN_GAP.
' =========================
Function GeometryFits(x1 As Double, gap As Double, apertureWidth As Double, elementWidth As Double) As Boolean
    GeometryFits = (gap >= MIN_GAP - EPS) And _
                   (x1 - elementWidth / 2 >= EDGE_MARGIN - EPS) And _
                   (x1 + 1.5 * elementWidth + gap <= apertureWidth - EDGE_MARGIN + EPS)
End Function

Function GridCount(first As Double, last As Double, stepValue As Double) As Long
    Dim intervals As Double
    If stepValue <= 0 Or last < first Then Err.Raise 1000, , "Step must be positive; max must be >= min."
    intervals = (last - first) / stepValue
    If intervals > 1000000 Then Err.Raise 1000, , "Too many grid intervals. Check the input."
    GridCount = CLng(Int(intervals + EPS)) + 1
End Function

' Up to six decimal places; commas are reserved for separating input parameters.
Function ParseNumber(token As String) As Double
    Dim localToken As String, value As Double
    localToken = Replace(Trim(token), ".", Mid(Format(0, "0.0"), 2, 1))
    If Not IsNumeric(localToken) Then Err.Raise 1000, , "Invalid number: " & token
    value = CDbl(localToken)
    If Abs(value - Round(value, 6)) > EPS Then Err.Raise 1000, , "Use at most 6 decimal places: " & token
    ParseNumber = Round(value, 6)
End Function

Function CoordinateText(ByVal value As Double) As String
    Dim result As String
    result = Replace(Format(value, "0.000000"), ",", ".")
    Do While Right(result, 1) = "0"
        result = Left(result, Len(result) - 1)
    Loop
    If Right(result, 1) = "." Then result = Left(result, Len(result) - 1)
    CoordinateText = result
End Function

Function ExportName(x1 As Double, gap As Double, phi_cut As Double, portNumber As Long) As String
    ExportName = CoordinateText(x1) & "_" & CoordinateText(gap) & "_" & _
                 Format(phi_cut, "000") & "_" & CStr(portNumber) & ".txt"
End Function

Function FarfieldItem(portNumber As Long) As String
    FarfieldItem = "Farfields\farfield (f=10) [" & CStr(portNumber) & "]"
End Function

' Waiting starts after FDSolver.Start returns; it cannot interrupt a blocking solve.
Sub WaitForFarfields()
    Dim waitStart As Date
    waitStart = Now
    Do
        DoEvents
        If ResultTree.DoesTreeItemExist(FarfieldItem(1)) And _
           ResultTree.DoesTreeItemExist(FarfieldItem(2)) Then Exit Sub
        If DateDiff("s", waitStart, Now) > 7200 Then
            Err.Raise 1001, , "Farfield wait timeout: expected separate results [1] and [2] at 10 GHz."
        End If
    Loop
End Sub

' =========================
' Export a 1D embedded element pattern: fixed phi, varying theta.
' =========================
Function ExportRealizedGain(filename As String, portNumber As Long, thetaStep As Double, phiVal As Double) As Boolean
    Dim fso As Object
    Set fso = CreateObject("Scripting.FileSystemObject")
    ' False means the file was already present; no plot or export is performed.
    If fso.FileExists(filename) Then Exit Function
    If Not ResultTree.DoesTreeItemExist(FarfieldItem(portNumber)) Then
        Err.Raise 1003, , "Missing result: " & FarfieldItem(portNumber)
    End If
    currentOperation = "Select farfield: " & filename
    SelectTreeItem FarfieldItem(portNumber)
    currentOperation = "Configure FarfieldPlot: " & filename
    With FarfieldPlot
        .SetPlotMode "Realized Gain"
        .Vary "angle1"
        .ThetaStep thetaStep
        .Phi phiVal
        .PlotType "cartesian"
        currentOperation = "FarfieldPlot.Plot: " & filename
        .Plot
    End With
    currentOperation = "ASCIIExport: " & filename
    With ASCIIExport
        .Reset
        .FileName filename
        .Execute
    End With
    currentOperation = "Verify exported file: " & filename
    If Not fso.FileExists(filename) Then Err.Raise 1003, , "Export did not create file: " & filename
    If fso.GetFile(filename).Size = 0 Then Err.Raise 1004, , "Export created an empty file: " & filename
    ExportRealizedGain = True
End Function

Sub WriteLog(filePath As String, txt As String)
    Dim fso As Object, file As Object
    Dim logFailure As String
    ' Logging is best-effort: a locked or unavailable log must not stop a solve.
    On Error GoTo LOG_ERROR
    Set fso = CreateObject("Scripting.FileSystemObject")
    Set file = fso.OpenTextFile(filePath, 8, True)
    file.WriteLine Format(Now, "yyyy-mm-dd hh:nn:ss") & " | " & txt
    file.Close
    Exit Sub

LOG_ERROR:
    logFailure = "Log warning " & CStr(Err.Number) & ": " & Err.Description
    On Error Resume Next
    If Not file Is Nothing Then file.Close
    ReportInformationToWindow logFailure & " | " & txt
    On Error GoTo 0
End Sub
