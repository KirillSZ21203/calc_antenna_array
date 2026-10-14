Option Explicit

' Run in the matching FWM project with geometry units in mm.
' Uses the existing 10 GHz, port 1 farfield monitor and solver settings.
' Before running: save a project copy; check theta includes -90 and +90 deg.
' The full existing theta range is retained; sampling step is 1 degree.
' DeleteResults clears previous FWM results for each new physical position.
' The timeout below covers waiting after FDSolver.Start returns.
Sub Main
    Dim positions As Variant
    Dim i As Long
    Dim filename As String
    Dim outputPath As String
    Dim logFile As String
    Dim fso As Object
    Dim failure As String
    Dim completed As Long

    On Error GoTo Failed
    Set fso = CreateObject("Scripting.FileSystemObject")
    outputPath = "C:\Users\kiril\OneDrive\Desktop\Student\Prog_diplom\Magister\calc_array\antarray\ml\fwm_exports\Farfield_Export_10GHz_1el\INFERENCE\"
    logFile = outputPath & "inference_export.log"
    If Not fso.FolderExists(outputPath) Then
        Err.Raise 1005, , "Create the output folder first: " & outputPath
    End If

    positions = Array(9.3, 16.7, 31.4, 47.6, 52.4, 68.6, 83.3, 90.7)

    ' Check every destination before changing the FWM model.
    For i = LBound(positions) To UBound(positions)
        filename = outputPath & CoordinateText(positions(i)) & ".txt"
        If fso.FileExists(filename) Then
            Err.Raise 1002, , "Output already exists: " & filename
        End If
    Next i

    WriteLog logFile, "START: 8 positions; theta step 1 deg; Realized Gain at 10 GHz."
    RebuildOnParametricChange False, False
    For i = LBound(positions) To UBound(positions)
        WriteLog logFile, "Run x1=" & CoordinateText(positions(i))
        StoreParameter "x1", CoordinateText(positions(i))
        Rebuild
        DeleteResults
        FDSolver.Start
        WaitForFarfield

        filename = outputPath & CoordinateText(positions(i)) & ".txt"
        ExportRealizedGain filename, 0
        WriteLog logFile, "Exported: " & filename
        completed = completed + 1
        ReportInformationToWindow "Completed positions: " & CStr(completed) & "/8"
    Next i

    WriteLog logFile, "DONE: 8 files exported."
    MsgBox "Completed: 8 positions, 8 files." & vbCrLf & outputPath, vbInformation
    Exit Sub

Failed:
    failure = Err.Description
    ' Log errors only to .log; never append diagnostics to FWM data files.
    On Error Resume Next
    If logFile <> "" Then WriteLog logFile, "ERROR: " & failure
    On Error GoTo 0
    MsgBox "Export stopped. Completed positions: " & CStr(completed) & "/8" & _
           vbCrLf & failure, vbCritical
End Sub

' Coordinates use a decimal point regardless of Windows regional settings.
Function CoordinateText(ByVal value As Double) As String
    CoordinateText = Replace(Format(value, "00.0"), ",", ".")
End Function

Sub WaitForFarfield()
    Dim waitStart As Date
    waitStart = Now
    Do
        DoEvents
        If ResultTree.DoesTreeItemExist("Farfields\farfield (f=10) [1]") Then Exit Sub
        If DateDiff("s", waitStart, Now) > 7200 Then
            Err.Raise 1001, , "Farfield wait timeout (2 hours)."
        End If
    Loop
End Sub

Sub ExportRealizedGain(filename As String, phiValue As Double)
    Dim fso As Object
    Set fso = CreateObject("Scripting.FileSystemObject")
    If fso.FileExists(filename) Then
        Err.Raise 1002, , "Output already exists: " & filename
    End If

    SelectTreeItem "Farfields\farfield (f=10) [1]"
    With FarfieldPlot
        .SetPlotMode "Realized Gain"
        .Vary "angle1"
        .ThetaStep 1
        .Phi phiValue
        .PlotType "cartesian"
        .Plot
    End With
    With ASCIIExport
        .Reset
        .FileName filename
        .Execute
    End With

    If Not fso.FileExists(filename) Then
        Err.Raise 1003, , "Export did not create file: " & filename
    End If
    If fso.GetFile(filename).Size = 0 Then
        Err.Raise 1004, , "Export created an empty file: " & filename
    End If
End Sub

Sub WriteLog(filePath As String, message As String)
    Dim fso As Object
    Dim stream As Object
    Set fso = CreateObject("Scripting.FileSystemObject")
    Set stream = fso.OpenTextFile(filePath, 8, True)
    stream.WriteLine Format(Now, "yyyy-mm-dd hh:nn:ss") & " | " & message
    stream.Close
End Sub
