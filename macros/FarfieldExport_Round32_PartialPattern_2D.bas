Option Explicit

Private Const PORT_COUNT As Long = 32
Private Const MONITOR_NAME As String = "Farfield (PAA_FA_FREQ)"
Private Const DEFAULT_FOLDER As String = "antarray\ml\fwm_exports\Farfield_Export_10GHz_32el_Random"

Sub Main()
    Dim fso As Object, matcher As Object
    Dim configId As String, relativeFolder As String, repoRoot As String, root As String, folder As String, filename As String
    Dim item As String, stage As String, port As Long

    On Error GoTo Failed
    stage = "Select configuration and export folder"
    Set fso = CreateObject("Scripting.FileSystemObject")
    Set matcher = CreateObject("VBScript.RegExp")
    matcher.Pattern = "^round32_D150_seed[0-9]{2}$"
    configId = Trim$(InputBox("Configuration ID from the matching TSV:", "32 port maps", "round32_D150_seed01"))
    If configId = "" Then Exit Sub
    If Not matcher.Test(configId) Then Err.Raise 1101, , "Expected an ID such as round32_D150_seed01."
    relativeFolder = Trim$(InputBox("Export folder relative to the repository root:", _
                                    "32 port maps", DEFAULT_FOLDER))
    If relativeFolder = "" Then Exit Sub
    relativeFolder = Replace(relativeFolder, "/", "\")
    If Left$(relativeFolder, 1) = "\" Or InStr(relativeFolder, ":") > 0 Then
        Err.Raise 1102, , "Enter a path relative to the repository root."
    End If
    repoRoot = FindRepositoryRoot(fso, GetProjectPath("Result"))
    If repoRoot = "" Then repoRoot = FindRepositoryRoot(fso, CurDir$)
    If repoRoot = "" Then repoRoot = ChooseRepositoryRoot(fso)
    If repoRoot = "" Then Exit Sub
    root = fso.GetAbsolutePathName(fso.BuildPath(repoRoot, relativeFolder))
    If Not fso.FolderExists(root) Then Err.Raise 1107, , "Export folder does not exist: " & root

    stage = "Check all stored port farfields"
    For port = 1 To PORT_COUNT
        item = PortItem(port)
        If Not ResultTree.DoesTreeItemExist(item) Then Err.Raise 1103, , "Missing result: " & item
    Next port

    stage = "Create export directory"
    root = fso.BuildPath(root, "2D_Partial_Patterns")
    If Not fso.FolderExists(root) Then fso.CreateFolder root
    folder = fso.BuildPath(root, configId & "_" & Format$(Now, "yyyy-mm-dd_hh.nn.ss"))
    If fso.FolderExists(folder) Then Err.Raise 1104, , "Folder already exists: " & folder
    fso.CreateFolder folder

    For port = 1 To PORT_COUNT
        item = PortItem(port)
        stage = "Select " & item
        If Not SelectTreeItem(item & "\Abs") Then
            If Not SelectTreeItem(item) Then Err.Raise 1105, , "Cannot select: " & item
        End If
        stage = "Plot port " & CStr(port)
        With FarfieldPlot
            .Reset
            .SetPlotMode "Realized Gain"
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
        filename = fso.BuildPath(folder, configId & "_port" & Format$(port, "00") & "_2d.txt")
        stage = "Export " & filename
        With ASCIIExport
            .Reset
            .FileName filename
            .Execute
        End With
        If Not fso.FileExists(filename) Then Err.Raise 1106, , "Export file missing."
    Next port
    MsgBox "32 port maps exported. Run array2d_train --check-data to validate the grids." & vbCrLf & folder, vbInformation
    Exit Sub

Failed:
    MsgBox stage & vbCrLf & Err.Description, vbCritical
End Sub

Private Function FindRepositoryRoot(ByVal fso As Object, ByVal startFolder As String) As String
    Dim folder As String
    If startFolder = "" Then Exit Function
    folder = fso.GetAbsolutePathName(startFolder)
    Do While folder <> ""
        If fso.FileExists(fso.BuildPath(folder, "pyproject.toml")) And _
           fso.FolderExists(fso.BuildPath(folder, "antarray\ml\round32")) Then
            FindRepositoryRoot = folder
            Exit Function
        End If
        folder = fso.GetParentFolderName(folder)
    Loop
End Function

Private Function ChooseRepositoryRoot(ByVal fso As Object) As String
    Dim shellApp As Object, selected As Object, folder As String
    Set shellApp = CreateObject("Shell.Application")
    Set selected = shellApp.BrowseForFolder(0, "Select the calc_array repository folder.", 1)
    If selected Is Nothing Then Exit Function
    folder = FindRepositoryRoot(fso, CStr(selected.Self.Path))
    If folder = "" Then Err.Raise 1108, , "The selected folder is outside the calc_array repository."
    ChooseRepositoryRoot = folder
End Function

Private Function PortItem(ByVal port As Long) As String
    PortItem = "Farfields\" & MONITOR_NAME & " [" & CStr(port) & "]"
End Function
