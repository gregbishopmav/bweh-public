// "Bweh.exe": the double-click launcher of the portable folder (compiled by build_gui.ps1 with the
// C# compiler that ships with Windows, .NET Framework 4). It starts runtime\pythonw.exe src\gui.py from its own
// folder, with the bundled ffmpeg first on PATH and nothing from the PC's own Python mixed in.
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

static class TennisEditorLauncher
{
    [STAThread]
    static int Main(string[] args)
    {
        string b = AppDomain.CurrentDomain.BaseDirectory;
        string py = Path.Combine(b, "runtime", "pythonw.exe");
        string gui = Path.Combine(b, "src", "gui.py");
        if (!File.Exists(py) || !File.Exists(gui))
        {
            MessageBox.Show("This Bweh folder is incomplete (missing runtime\\pythonw.exe or src\\gui.py).\n" +
                            "Unzip the whole Bweh zip first, then start Bweh.exe from the unzipped folder.", "Bweh", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        string a = "\"" + gui + "\"";
        foreach (string x in args) a += " \"" + x.Replace("\"", "") + "\"";
        var psi = new ProcessStartInfo(py, a);
        psi.UseShellExecute = false;
        psi.WorkingDirectory = Path.Combine(b, "src");
        var env = psi.EnvironmentVariables;
        string path = env.ContainsKey("PATH") ? env["PATH"] : "";
        env["PATH"] = Path.Combine(b, "ffmpeg", "bin") + ";" + Path.Combine(b, "runtime") + ";" +
                      Path.Combine(b, "runtime", "Scripts") + ";" + path;
        env["PYTHONNOUSERSITE"] = "1";
        env["PYTHONUTF8"] = "1";
        env.Remove("PYTHONHOME");
        env.Remove("PYTHONPATH");
        try
        {
            Process.Start(psi);
        }
        catch (Exception ex)
        {
            MessageBox.Show("Could not start Bweh:\n" + ex.Message, "Bweh",
                            MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        return 0;
    }
}
