Option Explicit

' Run as a Control Macro in a working COPY of the full 32-element CST 3D project.
' The project must already have phased simultaneous excitation and a 10 GHz monitor.
Private Const OUTPUT_ROOT As String = "C:\Users\kiril\OneDrive\Desktop\Student\Prog_diplom\Magister\calc_array\antarray\ml\fwm_exports\Farfield_Export_10GHz_32el_Random\3D_Patterns"
Private Const SCAN_THETA As String = "PAA_FA_SCANTHETA"
Private Const SCAN_PHI As String = "PAA_FA_SCANPHI"
' Optional exact tree path for projects with a custom name for the summed result.
Private Const SUMMED_FARFIELD As String = ""
Private Const RESUME_EXISTING_EXPORTS As Boolean = True

Sub Main()
    Dim fso As Object, directions As Variant, pair As Variant
    Dim seed As String, theta As String, phi As String, folder As String
    Dim filename As String, item As String, stamp As String, stage As String
    Dim prefix As String, suffix As String
    Dim i As Long, completed As Long, skipped As Long

    On Error GoTo Failed
    stage = "Check the full array project"
    seed = Trim$(InputBox("Seed number of the open full array project (e.g. 01):", _
                         "Round32 scan sweep", "01"))
    If seed = "" Then Exit Sub
    If Len(seed) > 2 Or seed Like "*[!0-9]*" Then Err.Raise 1130, , "Enter a seed number from 0 to 99."
    seed = Format$(CLng(seed), "00")
    If Not DoesParameterExist(SCAN_THETA) Or Not DoesParameterExist(SCAN_PHI) Then
        Err.Raise 1131, , "Open the full-array 3D project with PAA_FA_SCANTHETA and PAA_FA_SCANPHI."
    End If
    If MsgBox("Run the scan sweep for seed" & seed & "?" & vbCrLf & _
              "The runs replace the current CST results. Continue only in a working copy.", _
              vbOkCancel + vbExclamation, "Round32 scan sweep") <> vbOK Then Exit Sub

    stage = "Prepare output directory"
    Set fso = CreateObject("Scripting.FileSystemObject")
    If Not fso.FolderExists(OUTPUT_ROOT) Then fso.CreateFolder OUTPUT_ROOT
    folder = fso.BuildPath(OUTPUT_ROOT, "seed" & seed & "_scans")
    If Not fso.FolderExists(folder) Then fso.CreateFolder folder
    prefix = "round32_D150_seed" & seed & "_"
    directions = Array(Array(0, 45), Array(0, 90), Array(45, 0), Array(45, 45), _
                       Array(45, 90), Array(90, 0), Array(90, 45), Array(90, 90))

    For i = LBound(directions) To UBound(directions)
        pair = directions(i)
        theta = CStr(pair(0))
        phi = CStr(pair(1))
        stage = "Check export: theta_0=" & theta & ", phi_0=" & phi
        suffix = "_scan_theta" & theta & "_phi" & phi & ".txt"
        If RESUME_EXISTING_EXPORTS And HasSavedExport(fso, folder, prefix, suffix) Then
            skipped = skipped + 1
            ReportInformationToWindow "Skip existing export: " & folder
        Else
            item = ""
            stage = "Check current CST result: theta_0=" & theta & ", phi_0=" & phi
            If RestoreDoubleParameter(SCAN_THETA) = CDbl(theta) And _
               RestoreDoubleParameter(SCAN_PHI) = CDbl(phi) Then
                item = Confirm10GHzExport(fso, theta, phi)
            End If

            If item = "" Then
                stage = "Set scan parameters: theta_0=" & theta & ", phi_0=" & phi
                StoreParameter SCAN_THETA, theta
                StoreParameter SCAN_PHI, phi
                ' Rebuild clears the previous results and reports whether it succeeded.
                If Not Rebuild() Then Err.Raise 1137, , "CST could not rebuild the project. See Messages."

                stage = "Run solver: theta_0=" & theta & ", phi_0=" & phi
                If RunSolver() Then
                    item = FindSummedFarfield()
                Else
                    item = Confirm10GHzExport(fso, theta, phi)
                    If item = "" Then
                        Err.Raise 1132, , "Solver did not report success. See CST Messages or:" & vbCrLf & _
                                          fso.BuildPath(GetProjectPath("Result"), "Model.log")
                    End If
                End If
            End If

            stage = "Export: theta_0=" & theta & ", phi_0=" & phi
            stamp = Format$(Now, "yyyy-mm-dd_hh.nn.ss")
            filename = fso.BuildPath(folder, prefix & stamp & suffix)
            ExportDirectivity item, filename, fso
            completed = completed + 1
            ReportInformationToWindow filename
        End If
    Next i
    MsgBox "New exports: " & CStr(completed) & ", already saved: " & CStr(skipped) & vbCrLf & _
           folder, vbInformation
    Exit Sub
Failed:
    MsgBox stage & vbCrLf & Err.Description & vbCrLf & "New exports: " & CStr(completed) & _
           ", already saved: " & CStr(skipped), vbCritical
End Sub

Private Function HasSavedExport(ByVal fso As Object, ByVal folder As String, _
                                ByVal prefix As String, ByVal suffix As String) As Boolean
    Dim file As Object, pattern As String

    If Not fso.FolderExists(folder) Then Exit Function
    pattern = prefix & "####-##-##_##.##.##" & suffix
    For Each file In fso.GetFolder(folder).Files
        If file.Name Like pattern And file.Size > 0 Then
            HasSavedExport = True
            Exit Function
        End If
    Next file
End Function

Private Function Confirm10GHzExport(ByVal fso As Object, ByVal theta As String, ByVal phi As String) As String
    Const ERROR_MARKER As String = "*** error ***"
    Const DATABASE_ERROR As String = "post processing: writing of result database failed."
    Dim logPath As String, logText As String, item As String, issue As String, errorTail As String
    Dim stream As Object, frequencyEntry As Object
    Dim answer As Long, errorPos As Long, postPos As Long, convergencePos As Long

    logPath = fso.BuildPath(GetProjectPath("Result"), "Model.log")
    If Not fso.FileExists(logPath) Then Exit Function
    Set stream = fso.OpenTextFile(logPath, 1)
    logText = LCase$(stream.ReadAll)
    stream.Close

    postPos = InStr(logText, "postprocessing finished")
    If postPos = 0 Then Exit Function

    ' CST can calculate the 10 GHz monitor after other frequency samples.
    Set frequencyEntry = CreateObject("VBScript.RegExp")
    frequencyEntry.Pattern = "\bcalculation[ \t]+[0-9]+([ \t]+of[ \t]+[0-9]+)?[ \t]*\(frequency:[ \t]*10(\.0+)?[ \t]+ghz\)"
    If Not frequencyEntry.Test(Left$(logText, postPos - 1)) Then Exit Function
    If InStr(logText, "the broadband frequency sweep convergence criterion has not yet been satisfied") > 0 Then
        issue = "The broadband frequency sweep did not converge." & vbCrLf
    End If

    ' Accept only this specific database error, after farfield postprocessing finished.
    errorPos = InStr(logText, ERROR_MARKER)
    If errorPos > 0 Then
        If errorPos <= postPos Then Exit Function
        errorTail = Mid$(logText, errorPos + Len(ERROR_MARKER))
        If InStr(errorTail, ERROR_MARKER) > 0 Then Exit Function
        errorTail = Trim$(Replace(Replace(errorTail, vbCr, " "), vbLf, " "))
        If Left$(errorTail, Len(DATABASE_ERROR)) <> DATABASE_ERROR Then Exit Function
        If InStr(Left$(logText, errorPos - 1), DATABASE_ERROR) > 0 Then Exit Function
        issue = issue & "CST could not write the result database after postprocessing." & vbCrLf
        logText = Replace(logText, DATABASE_ERROR, "")
    End If
    ' A failed port solve or cancelled run must never pass this exception.
    If InStr(logText, "failed") > 0 Or InStr(logText, "cancel") > 0 Or InStr(logText, "abort") > 0 Then Exit Function
    If issue = "" Then
        convergencePos = InStr(logText, "all broadband sweep convergence criteria have been satisfied")
        If convergencePos = 0 Or convergencePos >= postPos Then Exit Function
        issue = "The solver log confirms broadband convergence and completed postprocessing." & vbCrLf
    End If

    item = FindSummedFarfield(False)
    If item = "" Then Exit Function
    answer = MsgBox("CST saved a summed 10 GHz farfield for theta_0=" & theta & ", phi_0=" & phi & "." & vbCrLf & _
                    issue & _
                    "Export the saved 10 GHz result and continue?" & vbCrLf & _
                    logPath, vbYesNoCancel + vbExclamation + vbDefaultButton2, "10 GHz farfield")
    If answer = vbCancel Then Err.Raise 1138, , "Sweep stopped by the user."
    If answer = vbYes Then
        ReportInformationToWindow "Exporting saved 10 GHz farfield for theta_0=" & theta & ", phi_0=" & phi & _
                                  ": " & Replace(issue, vbCrLf, " ") & logPath
        Confirm10GHzExport = item
    End If
End Function

Private Function FindSummedFarfield(Optional ByVal required As Boolean = True) As String
    Dim item As String, itemName As String, Monitor As String
    Dim primary As String, fallback As String, bracket As Long
    Dim primaryCount As Long, fallbackCount As Long

    If SUMMED_FARFIELD <> "" Then
        If Not ResultTree.DoesTreeItemExist(SUMMED_FARFIELD) Then
            If Not required Then Exit Function
            Err.Raise 1134, , "Missing configured summed farfield: " & SUMMED_FARFIELD
        End If
        FindSummedFarfield = SUMMED_FARFIELD
        Exit Function
    End If

    item = ResultTree.GetFirstChildName("Farfields")
    Do While item <> ""
        itemName = LCase$(Mid$(item, InStrRev(item, "\") + 1))
        bracket = InStr(itemName, " [array scanning")
        If bracket > 0 Then
            Monitor = Left$(itemName, bracket - 1)
            Select Case Monitor
                Case "farfield (paa_fa_freq)"
                    primary = item
                    primaryCount = primaryCount + 1
                Case "farfield (f=10)"
                    fallback = item
                    fallbackCount = fallbackCount + 1
            End Select
        End If
        item = ResultTree.GetNextItemName(item)
    Loop
    ' Generated full-array projects may contain both monitors at 10 GHz.
    If primaryCount = 1 Then
        FindSummedFarfield = primary
    ElseIf primaryCount = 0 And fallbackCount = 1 Then
        FindSummedFarfield = fallback
    ElseIf Not required Then
        Exit Function
    ElseIf primaryCount = 0 And fallbackCount = 0 Then
        Err.Raise 1136, , "No Array Scanning farfield found. Check simultaneous excitation or set SUMMED_FARFIELD."
    Else
        Err.Raise 1135, , "More than one summed result for the monitor. Set SUMMED_FARFIELD to the exact tree path."
    End If
End Function

Private Function TryRawDirectivity(ByVal item As String, ByVal plotType As String, ByVal rawFile As String) As Boolean
    Dim errorText As String, errorNumber As Long
    On Error GoTo Failed
    If Not SelectTreeItem(item) Then
        If Not SelectTreeItem(item & "\Abs") Then Err.Raise 1133, , "Cannot select: " & item
    End If
    FarfieldArray.UseArray False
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
        .PlotType plotType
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
    TryRawDirectivity = True
    Exit Function
Failed:
    errorNumber = Err.Number
    errorText = Err.Description
    If InStr(LCase$(errorText), "no plot data available for export") > 0 Then Exit Function
    Err.Raise errorNumber, , errorText
End Function

' Convert the native front hemisphere to the project's signed-theta grid.
Private Sub ExportDirectivity(ByVal item As String, ByVal filename As String, ByVal fso As Object)
    Dim rawFile As String, tempFile As String, folder As String
    Dim source As Object, Output As Object, cells As Variant, grid(0 To 90, 0 To 359) As String
    Dim row As String, heading As String, divider As String, payload As String
    Dim t As Long, p As Long, srcT As Long, srcP As Long, i As Long
    Dim td As Double, pd As Double, failure As String

    On Error GoTo Failed
    If fso.FileExists(filename) Then Err.Raise 1120, , "Output already exists: " & filename
    folder = fso.GetParentFolderName(filename)
    rawFile = fso.BuildPath(folder, fso.GetTempName & ".cst-raw.txt")
    tempFile = fso.BuildPath(folder, fso.GetTempName)
    If Not TryRawDirectivity(item, "3d", rawFile) Then
        If fso.FileExists(rawFile) Then fso.DeleteFile rawFile
        ReportInformationToWindow "3D plot has no export data. Trying the same farfield as a 2D theta/phi map."
        ResultTree.RefreshView
        If Not TryRawDirectivity(item, "2d", rawFile) Then
            Err.Raise 1126, , "No plot data available in 3D or 2D for: " & item
        End If
    End If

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

    Set Output = fso.CreateTextFile(tempFile, False)
    Output.WriteLine heading
    Output.WriteLine divider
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
                For i = 4 To 6 STEP 2
                    pd = Val(cells(i)) + 180#
                    pd = pd - 360# * Int(pd / 360#)
                    cells(i) = Trim$(Str$(pd))
                Next i
            End If
            Output.WriteLine Join(cells, " ")
        Next t
    Next p
    Output.Close
    fso.MoveFile tempFile, filename
    fso.DeleteFile rawFile
    Exit Sub
Failed:
    failure = Err.Description
    On Error Resume Next
    If Not source Is Nothing Then source.Close
    If Not Output Is Nothing Then Output.Close
    If tempFile <> "" Then
        If fso.FileExists(tempFile) Then fso.DeleteFile tempFile
    End If
    If rawFile <> "" Then
        If fso.FileExists(rawFile) Then failure = failure & vbCrLf & "Raw CST export: " & rawFile
    End If
    On Error GoTo 0
    Err.Raise 1125, , failure
End Sub
