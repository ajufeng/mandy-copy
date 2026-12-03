using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Windows.Forms;

[assembly: AssemblyTitle("Mandy Update Launcher")]
[assembly: AssemblyProduct("Mandy Update")]
[assembly: AssemblyDescription("Launcher for the Mandy D3D12 runtime")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]

namespace MandyUpdateLauncher
{
    internal sealed class LaunchProfile
    {
        public readonly string Name;
        public readonly string Resolution;
        public readonly string Lowest;
        public readonly string DlssMode;
        public readonly bool UsesF1Settings;

        public LaunchProfile(string name, string resolution, string lowest, string dlssMode)
            : this(name, resolution, lowest, dlssMode, false)
        {
        }

        public LaunchProfile(string name, string resolution, string lowest, string dlssMode, bool usesF1Settings)
        {
            Name = name;
            Resolution = resolution;
            Lowest = lowest;
            DlssMode = dlssMode;
            UsesF1Settings = usesF1Settings;
        }

        public bool IsDlss
        {
            get { return !String.IsNullOrEmpty(DlssMode); }
        }

        public override string ToString()
        {
            return Name;
        }
    }

    internal static class Program
    {
        [STAThread]
        private static void Main()
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new LauncherForm());
        }
    }

    internal sealed class LauncherForm : Form
    {
        private sealed class F1Option
        {
            public readonly string Value;
            public readonly string Label;

            public F1Option(string value, string label)
            {
                Value = value;
                Label = label;
            }

            public override string ToString()
            {
                return Label;
            }
        }

        private sealed class F1Setting
        {
            public readonly string Key;
            public readonly string Label;
            public readonly string Category;
            public readonly F1Option[] Options;

            public F1Setting(string key, string label, string category, params F1Option[] options)
            {
                Key = key;
                Label = label;
                Category = category;
                Options = options;
            }
        }

        private sealed class PrecompilePlan
        {
            public int Jobs;
            public int CpuLimit;
            public int MemoryLimit;
            public double AvailableGiB;
            public double ReserveGiB;
            public string Warning;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct MemoryStatus
        {
            public uint Length;
            public uint MemoryLoad;
            public ulong TotalPhysical;
            public ulong AvailablePhysical;
            public ulong TotalPageFile;
            public ulong AvailablePageFile;
            public ulong TotalVirtual;
            public ulong AvailableVirtual;
            public ulong AvailableExtendedVirtual;
        }

        [DllImport("kernel32.dll", SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool GlobalMemoryStatusEx(ref MemoryStatus buffer);

        private const string GameExecutable = "game_scarlett_master.exe";
        private const ulong GiB = 1024UL * 1024UL * 1024UL;
        private const ulong MemoryPerWorker = 1536UL * 1024UL * 1024UL;
        private static readonly Color Background = Color.FromArgb(17, 20, 25);
        private static readonly Color Surface = Color.FromArgb(27, 32, 40);
        private static readonly Color Muted = Color.FromArgb(159, 169, 183);
        private static readonly Color Accent = Color.FromArgb(130, 205, 112);

        private static F1Option DefaultOption(string label)
        {
            return new F1Option(null, label);
        }

        private static F1Option Option(string value, string label)
        {
            return new F1Option(value, label);
        }

        private readonly List<F1Setting> _f1Settings = new List<F1Setting>
        {
            new F1Setting("LEONIDA_UPSCALE", "Upscaler", "Display and graphics",
                Option("", "Game own"), Option("dlss", "DLSS"), Option("stretch", "Stretch")),
            new F1Setting("LEONIDA_RENDER_SCALE", "Render scale", "Display and graphics",
                Option("", "Game default"), Option("0.6667", "0.667 - Quality"), Option("0.6", "0.600 - Balanced"),
                Option("0.5", "0.500 - Performance"), Option("0.3333", "0.333 - Ultra Performance"), Option("0.75", "0.750")),
            new F1Setting("LEONIDA_FRAME_GEN", "DLSS Frame Generation", "Display and graphics",
                Option("", "Off"), Option("2", "2x"), Option("3", "3x"), Option("4", "4x"),
                Option("5", "5x"), Option("6", "6x")),
            new F1Setting("LEONIDA_FSR_FRAMEGEN", "FSR 3 Frame Generation", "Display and graphics",
                Option("", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_ASPECT", "Window shape", "Display and graphics",
                Option("", "16:9 / game"), Option("21:9", "21:9"), Option("32:9", "32:9"), Option("auto", "Match screen")),
            new F1Setting("LEONIDA_PRESENT_SCALE", "Picture in wide window", "Display and graphics",
                Option("", "By window shape"), Option("fit", "Bars"), Option("stretch", "Stretch")),
            new F1Setting("LEONIDA_FULLSCREEN", "Fullscreen borderless", "Display and graphics",
                Option("", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_FPS_LINE", "FPS counter", "Display and graphics",
                Option("1", "On"), Option("0", "Off")),
            new F1Setting("LEONIDA_FPS_CAP", "Frame rate cap", "Display and graphics",
                Option("", "Game default (60)"), Option("30", "30 FPS"), Option("60", "60 FPS"),
                Option("120", "120 FPS"), Option("0", "Unlimited")),
            new F1Setting("LEONIDA_BVH_BUILDER", "Ray tracing", "Display and graphics",
                Option("", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_DLSS_PRESET", "DLSS model", "Display and graphics",
                Option("", "Default (K)"), Option("K", "K Transformer"), Option("J", "J Transformer"),
                Option("M", "M Transformer"), Option("L", "L Transformer")),
            new F1Setting("LEONIDA_DLSS_SHARPNESS", "DLSS sharpness", "Display and graphics",
                Option("0", "0"), Option("0.25", "0.25"),
                Option("0.5", "0.5"), Option("0.75", "0.75"), Option("1", "1")),
            new F1Setting("LEONIDA_MENU_SMOOTH_MOTION", "NVIDIA Smooth Motion", "Display and graphics",
                Option("1", "On"), Option("0", "Off")),
            new F1Setting("LEONIDA_MENU_CONSOLE", "Console profile", "Display and graphics",
                Option("series-s", "Series S"), Option("series-x", "Series X")),
            new F1Setting("LEONIDA_ADAPTER", "Graphics adapter", "Display and graphics",
                Option("", "Windows default"), Option("#0", "Adapter 0"), Option("#1", "Adapter 1"), Option("#2", "Adapter 2")),
            new F1Setting("LEONIDA_PANEL", "F3 stats panel", "Display and graphics",
                Option("", "Off"), Option("1", "On")),

            new F1Setting("LEONIDA_RELAY", "Relay mode", "Rendering and pipeline",
                Option("2", "2"), Option("1", "1"), Option("0", "Off")),
            new F1Setting("LEONIDA_RELAY_COPY", "Relay copy queue", "Rendering and pipeline",
                Option("0", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_FETCH_CHECK", "Fetch check", "Rendering and pipeline",
                Option("0", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_WIDE_BACK", "Wide copy back", "Rendering and pipeline",
                Option("0", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_CARD_STEPS", "Card steps", "Rendering and pipeline",
                Option("2", "2"), Option("1", "1"), Option("0", "Off")),
            new F1Setting("LEONIDA_SHOW_AFTER", "Show after", "Rendering and pipeline",
                Option("0", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_PIPELINE_WAIT_MS", "Pipeline wait", "Rendering and pipeline",
                Option("10000", "10,000 ms"), Option("30000", "30,000 ms"),
                Option("1000", "1,000 ms"), Option("0", "Skip wait")),

            new F1Setting("LEONIDA_TEXTURE_NO_WAIT", "Texture no-wait", "Textures and memory",
                Option("0", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_HEAP_RECHECK_EVERY", "Texture recheck interval", "Textures and memory",
                Option("", "Off"), Option("60", "Every 60 frames"), Option("15", "Every 15 frames")),
            new F1Setting("LEONIDA_NULL_SAMPLER_LINEAR", "Linear stand-in sampler", "Textures and memory",
                Option("", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_AMBIENT", "Ambient stand-in", "Textures and memory",
                Option("0", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_AMBIENT_AIR", "Fog cap", "Textures and memory",
                Option("1.5", "1.5"), Option("1", "1"), Option("2", "2"), Option("", "None")),
            new F1Setting("LEONIDA_NAN_SCRUB", "NaN scrub (rebuilds shaders)", "Textures and memory",
                Option("0", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_DYNAMIC_SLOTS", "Descriptor slots", "Textures and memory",
                Option("524288", "524,288"), Option("262144", "262,144"),
                Option("1000000", "1,000,000")),
            new F1Setting("LEONIDA_CARD_BUFFERS_MB", "Card buffers (MiB)", "Textures and memory",
                Option("1536", "1,536"), Option("1024", "1,024"),
                Option("2048", "2,048"), Option("512", "512"), Option("0", "Off")),

            new F1Setting("LEONIDA_THIN", "Thin", "Performance and advanced",
                Option("0", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_JOIN_PARTS", "Join parts", "Performance and advanced",
                Option("8", "8"), Option("4", "4"),
                Option("16", "16"), Option("1", "1")),
            new F1Setting("LEONIDA_JOIN_COPIES", "Join copies", "Performance and advanced",
                Option("0", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_UPLOAD_AHEAD", "Upload ahead", "Performance and advanced",
                Option("0", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_INDIRECT_WINDOW", "Indirect window", "Performance and advanced",
                Option("0", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_INDIRECT_BATCH", "Indirect batch", "Performance and advanced",
                Option("2", "2"), Option("1", "1"), Option("0", "Off")),
            new F1Setting("LEONIDA_CARD_REHASH_RUNS", "Card rehash runs", "Performance and advanced",
                Option("0", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_MAP_THREADS", "Map threads", "Performance and advanced",
                Option("0", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_TITLE_PRIORITIES", "Title thread priorities", "Performance and advanced",
                Option("0", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_CARD_AWAKE", "Keep GPU awake", "Performance and advanced",
                Option("0", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_OWN_UPSCALER", "Force game's own upscaler", "Performance and advanced",
                Option("", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_VIPATCH_NO_VIGNETTE", "Disable vignette patch", "Performance and advanced",
                Option("", "Off"), Option("1", "On")),
            new F1Setting("LEONIDA_D3D12_DRED", "D3D12 crash breadcrumbs", "Performance and advanced",
                Option("light", "Light"), Option("", "Off"))
        };

        private static string LauncherDirectory
        {
            get { return Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location); }
        }

        private static Image LoadProfileImage()
        {
            const string resourceName = "MandyUpdateLauncher.profile.png";
            using (Stream stream = Assembly.GetExecutingAssembly().GetManifestResourceStream(resourceName))
            {
                if (stream == null)
                    throw new IOException("The portable launcher is missing its embedded profile image.");
                using (Bitmap source = new Bitmap(stream))
                    return new Bitmap(source);
            }
        }

        private readonly List<LaunchProfile> _profiles = new List<LaunchProfile>
        {
            new LaunchProfile("Series X - Dynamic 1080-1440p (recommended)", null, "1080", null),
            new LaunchProfile("Custom - use launcher F1 settings", null, null, null, true),
            new LaunchProfile("Series X - Fixed 1440p (game upscaler)", "1440", null, null),
            new LaunchProfile("Series X - DLSS Quality (experimental)", null, null, "quality"),
            new LaunchProfile("Series X - DLSS Balanced (experimental)", null, null, "balanced"),
            new LaunchProfile("Series X - DLSS Performance (experimental)", null, null, "performance"),
            new LaunchProfile("Series X - DLSS Ultra Performance (experimental)", null, null, "ultra")
        };

        private readonly TextBox _gamePath = new TextBox();
        private readonly TextBox _nvidiaSdkPath = new TextBox();
        private readonly ComboBox _profile = new ComboBox();
        private readonly CheckBox _precompile = new CheckBox();
        private readonly CheckBox _fullWarm = new CheckBox();
        private readonly CheckBox _writeLog = new CheckBox();
        private readonly Label _status = new Label();
        private readonly Label _saveInfo = new Label();
        private readonly Label _cacheInfo = new Label();
        private readonly Label _profileNote = new Label();
        private readonly ProgressBar _progress = new ProgressBar();
        private readonly Label _progressStage = new Label();
        private readonly RichTextBox _progressOutput = new RichTextBox();
        private readonly RichTextBox _output = new RichTextBox();
        private readonly TabControl _outputTabs = new TabControl();
        private readonly Dictionary<string, ComboBox> _f1Controls = new Dictionary<string, ComboBox>();
        private readonly Button _launch = new Button();
        private readonly Button _check = new Button();
        private readonly Button _stop = new Button();
        private Process _process;
        private bool _isDryRun;
        private int _precompileJobs = 1;

        public LauncherForm()
        {
            Text = "Mandy Update Launcher";
            StartPosition = FormStartPosition.CenterScreen;
            ClientSize = new Size(1000, 770);
            MinimumSize = new Size(900, 700);
            BackColor = Background;
            ForeColor = Color.FromArgb(234, 239, 244);
            Font = new Font("Segoe UI", 9.0f);
            AutoScaleMode = AutoScaleMode.Font;

            BuildWindow();
            LoadSettings();
            RefreshStatus();
            FormClosing += OnFormClosing;
        }

        private void BuildWindow()
        {
            TableLayoutPanel layout = new TableLayoutPanel();
            layout.Dock = DockStyle.Fill;
            layout.Padding = new Padding(18);
            layout.ColumnCount = 1;
            layout.RowCount = 4;
            layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 86));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 330));
            layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 58));
            Controls.Add(layout);

            Panel header = new Panel();
            header.Dock = DockStyle.Fill;
            header.BackColor = Background;
            PictureBox avatar = new PictureBox();
            avatar.Location = new Point(2, 7);
            avatar.Size = new Size(68, 68);
            avatar.SizeMode = PictureBoxSizeMode.Zoom;
            avatar.BackColor = Background;
            avatar.Image = LoadProfileImage();
            using (GraphicsPath circle = new GraphicsPath())
            {
                circle.AddEllipse(avatar.ClientRectangle);
                avatar.Region = new Region(circle);
            }
            Label title = new Label();
            title.Text = "MANDY UPDATE";
            title.Font = new Font("Segoe UI Semibold", 21.0f, FontStyle.Bold);
            title.ForeColor = Accent;
            title.Location = new Point(78, 1);
            title.AutoSize = true;
            Label subtitle = new Label();
            subtitle.Text = "Portable NVIDIA launcher  |  Runtime and precompile engine are beside the game";
            subtitle.ForeColor = Muted;
            subtitle.Location = new Point(81, 43);
            subtitle.AutoSize = true;
            LinkLabel repository = new LinkLabel();
            repository.Text = "GitHub: aldidigimap-pixel/mandy-nvidia";
            repository.LinkArea = new LinkArea(0, repository.Text.Length);
            repository.Location = new Point(600, 12);
            repository.Size = new Size(280, 22);
            repository.Anchor = AnchorStyles.Top | AnchorStyles.Left;
            repository.TextAlign = ContentAlignment.MiddleRight;
            repository.LinkColor = Muted;
            repository.ActiveLinkColor = Accent;
            repository.LinkClicked += delegate
            {
                try
                {
                    Process.Start(new ProcessStartInfo("https://github.com/aldidigimap-pixel/mandy-nvidia")
                    {
                        UseShellExecute = true
                    });
                }
                catch (Exception ex)
                {
                    MessageBox.Show(this, ex.Message, "Could not open GitHub repository",
                        MessageBoxButtons.OK, MessageBoxIcon.Error);
                }
            };
            header.Controls.Add(avatar);
            header.Controls.Add(title);
            header.Controls.Add(subtitle);
            header.Controls.Add(repository);
            layout.Controls.Add(header, 0, 0);

            Panel settings = new Panel();
            settings.Dock = DockStyle.Fill;
            settings.BackColor = Surface;
            settings.Padding = new Padding(16);
            layout.Controls.Add(settings, 0, 1);

            AddLabel(settings, "Game executable", 17, 17, 135, 25);
            _gamePath.Location = new Point(155, 14);
            _gamePath.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            _gamePath.Width = 680;
            _gamePath.BackColor = Color.FromArgb(14, 17, 21);
            _gamePath.ForeColor = ForeColor;
            Button browseGame = MakeButton("Browse...", 845, 12, 100);
            browseGame.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            browseGame.Click += delegate { BrowseGame(); };
            settings.Controls.Add(_gamePath);
            settings.Controls.Add(browseGame);

            AddLabel(settings, "Launch profile", 17, 58, 135, 25);
            _profile.Location = new Point(155, 55);
            _profile.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            _profile.Width = 790;
            _profile.DropDownStyle = ComboBoxStyle.DropDownList;
            _profile.BackColor = Color.FromArgb(14, 17, 21);
            _profile.ForeColor = ForeColor;
            foreach (LaunchProfile item in _profiles)
                _profile.Items.Add(item);
            _profile.SelectedIndex = 0;
            _profile.SelectedIndexChanged += delegate { UpdateProfileNote(); };
            settings.Controls.Add(_profile);

            _precompile.Text = "Precompile shaders and used pipelines before launch";
            _precompile.Checked = true;
            _precompile.AutoSize = true;
            _precompile.Location = new Point(155, 98);
            _precompile.ForeColor = ForeColor;
            settings.Controls.Add(_precompile);

            _writeLog.Text = "Write runtime log";
            _writeLog.Checked = true;
            _writeLog.AutoSize = true;
            _writeLog.Location = new Point(570, 98);
            _writeLog.ForeColor = ForeColor;
            settings.Controls.Add(_writeLog);

            _fullWarm.Text = "Full warm (all known; slower)";
            _fullWarm.AutoSize = true;
            _fullWarm.Location = new Point(700, 98);
            _fullWarm.ForeColor = ForeColor;
            _fullWarm.Enabled = _precompile.Checked;
            _precompile.CheckedChanged += delegate { _fullWarm.Enabled = _precompile.Checked; };
            settings.Controls.Add(_fullWarm);

            AddLabel(settings, "NVIDIA SDK folder", 17, 137, 135, 25);
            _nvidiaSdkPath.Location = new Point(155, 134);
            _nvidiaSdkPath.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            _nvidiaSdkPath.Width = 680;
            _nvidiaSdkPath.BackColor = Color.FromArgb(14, 17, 21);
            _nvidiaSdkPath.ForeColor = ForeColor;
            Button browseSdk = MakeButton("Browse...", 845, 132, 100);
            browseSdk.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            browseSdk.Click += delegate { BrowseNvidiaSdk(); };
            settings.Controls.Add(_nvidiaSdkPath);
            settings.Controls.Add(browseSdk);

            _profileNote.Location = new Point(155, 170);
            _profileNote.Size = new Size(790, 36);
            _profileNote.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            _profileNote.ForeColor = Muted;
            _profileNote.Text = "Choose the NVIDIA SDK root folder containing DLSS and Streamline (optional).";
            settings.Controls.Add(_profileNote);

            Panel statusPanel = new Panel();
            statusPanel.Location = new Point(16, 211);
            statusPanel.Size = new Size(930, 72);
            statusPanel.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            statusPanel.BackColor = Color.FromArgb(21, 25, 31);
            _status.Location = new Point(13, 8);
            _status.Size = new Size(760, 20);
            _status.Anchor = AnchorStyles.Top | AnchorStyles.Left;
            _status.Font = new Font("Segoe UI Semibold", 9.0f, FontStyle.Bold);
            _progress.Style = ProgressBarStyle.Marquee;
            _progress.MarqueeAnimationSpeed = 24;
            _progress.Visible = false;
            _saveInfo.Location = new Point(13, 30);
            _saveInfo.Size = new Size(900, 17);
            _saveInfo.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            _saveInfo.AutoEllipsis = true;
            _saveInfo.ForeColor = Muted;
            _cacheInfo.Location = new Point(13, 48);
            _cacheInfo.Size = new Size(900, 17);
            _cacheInfo.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            _cacheInfo.AutoEllipsis = true;
            _cacheInfo.ForeColor = Muted;
            statusPanel.Controls.Add(_status);
            statusPanel.Controls.Add(_saveInfo);
            statusPanel.Controls.Add(_cacheInfo);
            settings.Controls.Add(statusPanel);

            _outputTabs.Dock = DockStyle.Fill;
            _outputTabs.Font = new Font("Segoe UI", 9.0f);

            BuildF1SettingsTab();

            TabPage progressPage = new TabPage("Precompile progress");
            progressPage.BackColor = Background;
            progressPage.UseVisualStyleBackColor = false;
            TableLayoutPanel progressLayout = new TableLayoutPanel();
            progressLayout.Dock = DockStyle.Fill;
            progressLayout.Padding = new Padding(10);
            progressLayout.ColumnCount = 1;
            progressLayout.RowCount = 3;
            progressLayout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            progressLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 26));
            progressLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 20));
            progressLayout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            _progressStage.Text = "Worker count is selected automatically from CPU and available RAM.";
            _progressStage.Dock = DockStyle.Fill;
            _progressStage.ForeColor = Muted;
            _progressStage.AutoEllipsis = true;
            _progress.Dock = DockStyle.Fill;
            _progressOutput.Dock = DockStyle.Fill;
            _progressOutput.ReadOnly = true;
            _progressOutput.BackColor = Color.FromArgb(12, 15, 19);
            _progressOutput.ForeColor = Color.FromArgb(215, 224, 232);
            _progressOutput.BorderStyle = BorderStyle.FixedSingle;
            _progressOutput.Font = new Font("Consolas", 9.0f);
            progressLayout.Controls.Add(_progressStage, 0, 0);
            progressLayout.Controls.Add(_progress, 0, 1);
            progressLayout.Controls.Add(_progressOutput, 0, 2);
            progressPage.Controls.Add(progressLayout);

            TabPage logPage = new TabPage("Full log");
            logPage.BackColor = Background;
            logPage.UseVisualStyleBackColor = false;
            _output.Dock = DockStyle.Fill;
            _output.ReadOnly = true;
            _output.BackColor = Color.FromArgb(12, 15, 19);
            _output.ForeColor = Color.FromArgb(215, 224, 232);
            _output.BorderStyle = BorderStyle.FixedSingle;
            _output.Font = new Font("Consolas", 9.0f);
            logPage.Controls.Add(_output);
            _outputTabs.TabPages.Add(progressPage);
            _outputTabs.TabPages.Add(logPage);
            layout.Controls.Add(_outputTabs, 0, 2);

            FlowLayoutPanel buttons = new FlowLayoutPanel();
            buttons.Dock = DockStyle.Fill;
            buttons.FlowDirection = FlowDirection.RightToLeft;
            buttons.WrapContents = false;
            buttons.Padding = new Padding(0, 8, 0, 0);
            buttons.BackColor = Background;
            _launch.Text = "LAUNCH MANDY";
            _launch.Width = 160;
            _launch.Height = 38;
            _launch.BackColor = Accent;
            _launch.ForeColor = Color.FromArgb(13, 19, 13);
            _launch.FlatStyle = FlatStyle.Flat;
            _launch.Font = new Font("Segoe UI Semibold", 9.0f, FontStyle.Bold);
            _launch.Click += delegate { StartScript(false); };
            _stop.Text = "Stop";
            _stop.Width = 90;
            _stop.Height = 38;
            _stop.Enabled = false;
            _stop.Click += delegate { StopScript(); };
            _check.Text = "Check setup";
            _check.Width = 105;
            _check.Height = 38;
            _check.Click += delegate { StartScript(true); };
            Button settingsButton = MakeButton("F1 settings", 0, 0, 100);
            settingsButton.Height = 38;
            settingsButton.Click += delegate { _outputTabs.SelectedIndex = 0; };
            Button logsButton = MakeButton("Logs folder", 0, 0, 100);
            logsButton.Height = 38;
            logsButton.Click += delegate { OpenLogs(); };
            buttons.Controls.Add(_launch);
            buttons.Controls.Add(_stop);
            buttons.Controls.Add(_check);
            buttons.Controls.Add(settingsButton);
            buttons.Controls.Add(logsButton);
            layout.Controls.Add(buttons, 0, 3);
        }

        private void BuildF1SettingsTab()
        {
            TabPage page = new TabPage("F1 settings");
            page.BackColor = Background;
            page.UseVisualStyleBackColor = false;

            Panel toolbar = new Panel();
            toolbar.Dock = DockStyle.Top;
            toolbar.Height = 44;
            Label help = new Label();
            help.Text = "Reset clears saved F1 overrides; the selected launch profile remains active.";
            help.Location = new Point(10, 11);
            help.Size = new Size(520, 24);
            help.ForeColor = Muted;
            help.AutoEllipsis = true;
            toolbar.Controls.Add(help);

            FlowLayoutPanel actions = new FlowLayoutPanel();
            actions.Dock = DockStyle.Right;
            actions.Width = 360;
            actions.FlowDirection = FlowDirection.RightToLeft;
            actions.WrapContents = false;
            actions.Padding = new Padding(0, 5, 6, 0);
            Button save = MakeButton("Save F1 settings", 0, 0, 140);
            save.Click += delegate { SaveF1SettingsFromButton(); };
            Button reset = MakeButton("Reset F1 to defaults", 0, 0, 180);
            reset.Click += delegate { ResetF1Settings(); };
            actions.Controls.Add(save);
            actions.Controls.Add(reset);
            toolbar.Controls.Add(actions);
            page.Controls.Add(toolbar);

            Panel scroll = new Panel();
            scroll.Dock = DockStyle.Fill;
            scroll.AutoScroll = true;
            scroll.BackColor = Background;
            TableLayoutPanel grid = new TableLayoutPanel();
            grid.AutoSize = true;
            grid.AutoSizeMode = AutoSizeMode.GrowAndShrink;
            grid.Dock = DockStyle.Top;
            grid.ColumnCount = 2;
            grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 48));
            grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 52));
            grid.Padding = new Padding(10, 4, 10, 12);
            string category = null;
            foreach (F1Setting setting in _f1Settings)
            {
                if (setting.Category != category)
                {
                    category = setting.Category;
                    int categoryRow = grid.RowCount++;
                    grid.RowStyles.Add(new RowStyle(SizeType.Absolute, 30));
                    Label heading = new Label();
                    heading.Text = category.ToUpperInvariant();
                    heading.Dock = DockStyle.Fill;
                    heading.TextAlign = ContentAlignment.MiddleLeft;
                    heading.ForeColor = Accent;
                    heading.Font = new Font("Segoe UI Semibold", 9.0f, FontStyle.Bold);
                    grid.Controls.Add(heading, 0, categoryRow);
                    grid.SetColumnSpan(heading, 2);
                }

                int row = grid.RowCount++;
                grid.RowStyles.Add(new RowStyle(SizeType.Absolute, 34));
                Label label = new Label();
                label.Text = setting.Label;
                label.Dock = DockStyle.Fill;
                label.TextAlign = ContentAlignment.MiddleLeft;
                label.ForeColor = ForeColor;
                label.AutoEllipsis = true;

                ComboBox combo = new ComboBox();
                combo.Dock = DockStyle.Fill;
                combo.DropDownStyle = ComboBoxStyle.DropDownList;
                combo.BackColor = Color.FromArgb(14, 17, 21);
                combo.ForeColor = ForeColor;
                combo.Margin = new Padding(4, 3, 6, 3);
                combo.Items.Add(DefaultOption("Use launcher/profile default"));
                foreach (F1Option option in setting.Options)
                    combo.Items.Add(option);
                combo.SelectedIndex = 0;
                grid.Controls.Add(label, 0, row);
                grid.Controls.Add(combo, 1, row);
                _f1Controls.Add(setting.Key, combo);
            }

            grid.Width = scroll.ClientSize.Width;
            scroll.Resize += delegate { grid.Width = Math.Max(0, scroll.ClientSize.Width); };
            scroll.Controls.Add(grid);
            page.Controls.Add(scroll);
            _outputTabs.TabPages.Add(page);
        }

        private static void AddLabel(Control parent, string text, int x, int y, int width, int height)
        {
            Label label = new Label();
            label.Text = text;
            label.Location = new Point(x, y);
            label.Size = new Size(width, height);
            label.ForeColor = Muted;
            label.TextAlign = ContentAlignment.MiddleLeft;
            parent.Controls.Add(label);
        }

        private static Button MakeButton(string text, int x, int y, int width)
        {
            Button button = new Button();
            button.Text = text;
            button.Location = new Point(x, y);
            button.Size = new Size(width, 31);
            button.FlatStyle = FlatStyle.Flat;
            button.FlatAppearance.BorderColor = Color.FromArgb(65, 76, 90);
            button.BackColor = Color.FromArgb(38, 45, 54);
            button.ForeColor = Color.FromArgb(234, 239, 244);
            return button;
        }

        private void BrowseGame()
        {
            using (OpenFileDialog dialog = new OpenFileDialog())
            {
                dialog.Title = "Choose the game executable";
                dialog.Filter = "Game executable|game_scarlett_master.exe|Executable files|*.exe";
                dialog.FileName = Path.GetFileName(_gamePath.Text);
                string folder = Path.GetDirectoryName(_gamePath.Text);
                if (!String.IsNullOrEmpty(folder) && Directory.Exists(folder))
                    dialog.InitialDirectory = folder;
                if (dialog.ShowDialog(this) == DialogResult.OK)
                {
                    _gamePath.Text = dialog.FileName;
                    SaveSettings();
                    RefreshStatus();
                }
            }
        }

        private void BrowseNvidiaSdk()
        {
            using (FolderBrowserDialog dialog = new FolderBrowserDialog())
            {
                dialog.Description = "Choose the NVIDIA SDK root containing the DLSS and Streamline folders";
                string current = _nvidiaSdkPath.Text.Trim();
                if (!String.IsNullOrEmpty(current) && Directory.Exists(current))
                    dialog.SelectedPath = current;
                else
                {
                    string gameDir = Path.GetDirectoryName(_gamePath.Text.Trim());
                    if (!String.IsNullOrEmpty(gameDir) && Directory.Exists(gameDir))
                        dialog.SelectedPath = gameDir;
                }
                if (dialog.ShowDialog(this) == DialogResult.OK)
                {
                    _nvidiaSdkPath.Text = dialog.SelectedPath;
                    SaveSettings();
                    RefreshStatus();
                }
            }
        }

        private void LoadSettings()
        {
            string game = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, GameExecutable);
            string nvidiaSdk = String.Empty;
            bool nvidiaSdkConfigured = false;
            string profile = "0";
            string precompile = "1";
            string fullWarm = "0";
            string writeLog = "1";
            string path = SettingsFile;
            if (File.Exists(path))
            {
                foreach (string line in File.ReadAllLines(path, Encoding.UTF8))
                {
                    int split = line.IndexOf('=');
                    if (split < 0)
                        continue;
                    string key = line.Substring(0, split).Trim();
                    string value = line.Substring(split + 1);
                    if (key == "game_exe") game = value;
                    else if (key == "nvidia_sdk_dir")
                    {
                        nvidiaSdk = value;
                        nvidiaSdkConfigured = true;
                    }
                    else if (key == "profile") profile = value;
                    else if (key == "precompile") precompile = value;
                    else if (key == "full_warm") fullWarm = value;
                    else if (key == "write_log") writeLog = value;
                }
            }
            _gamePath.Text = game;
            _nvidiaSdkPath.Text = nvidiaSdkConfigured ? nvidiaSdk : DefaultNvidiaSdkRoot;
            int index;
            if (!Int32.TryParse(profile, out index) || index < 0 || index >= _profiles.Count)
                index = 0;
            _profile.SelectedIndex = index;
            _precompile.Checked = precompile != "0";
            _fullWarm.Checked = fullWarm == "1";
            _fullWarm.Enabled = _precompile.Checked;
            _writeLog.Checked = writeLog != "0";
            LoadF1Settings();
        }

        private void SaveSettings()
        {
            string folder = Path.GetDirectoryName(SettingsFile);
            Directory.CreateDirectory(folder);
            string content = "game_exe=" + _gamePath.Text.Trim() + Environment.NewLine
                + "nvidia_sdk_dir=" + _nvidiaSdkPath.Text.Trim() + Environment.NewLine
                + "profile=" + Math.Max(0, _profile.SelectedIndex).ToString() + Environment.NewLine
                + "precompile=" + (_precompile.Checked ? "1" : "0") + Environment.NewLine
                + "full_warm=" + (_fullWarm.Checked ? "1" : "0") + Environment.NewLine
                + "write_log=" + (_writeLog.Checked ? "1" : "0") + Environment.NewLine;
            File.WriteAllText(SettingsFile, content, new UTF8Encoding(false));
        }

        private string SettingsFile
        {
            get
            {
                return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                    "MandyUpdateLauncher", "settings.ini");
            }
        }

        private string DefaultNvidiaSdkRoot
        {
            get
            {
                string gameDir = Path.GetDirectoryName(_gamePath.Text.Trim());
                string gameSdk = String.IsNullOrEmpty(gameDir) ? null : Path.Combine(gameDir, "nvidia-sdk");
                if (!String.IsNullOrEmpty(gameSdk) && Directory.Exists(gameSdk))
                    return gameSdk;
                string launcherSdk = Path.Combine(LauncherDirectory, "nvidia-sdk");
                return Directory.Exists(launcherSdk) ? launcherSdk : String.Empty;
            }
        }

        private string NvidiaSdkRoot
        {
            get
            {
                string configured = _nvidiaSdkPath.Text.Trim();
                return String.IsNullOrEmpty(configured) ? DefaultNvidiaSdkRoot : configured;
            }
        }

        private void RefreshStatus()
        {
            string exe = _gamePath.Text.Trim();
            bool gameExists = File.Exists(exe);
            bool runtimeExists = File.Exists(RuntimeExecutable(exe));
            string build = runtimeExists ? "portable victory.exe found" : "victory.exe package missing";
            string sdkStatus = HasDlss(NvidiaSdkRoot) ? "DLSS" : null;
            if (HasStreamline(NvidiaSdkRoot))
                sdkStatus = String.IsNullOrEmpty(sdkStatus) ? "Streamline" : sdkStatus + " + Streamline";
            _status.Text = (gameExists ? "Game found" : "Game executable not found")
                + "  |  " + build
                + "  |  " + (String.IsNullOrEmpty(sdkStatus) ? "NVIDIA SDK not detected (optional)" : sdkStatus + " files found");
            _status.ForeColor = gameExists && runtimeExists ? Accent : Color.FromArgb(246, 184, 96);
            _saveInfo.Text = "Saves: " + DataDirectory;
            _cacheInfo.Text = "Shader cache: " + CacheDirectory;
            UpdateProfileNote();
        }

        private void UpdateProfileNote()
        {
            LaunchProfile profile = SelectedProfile;
            if (profile != null && profile.UsesF1Settings)
            {
                _profileNote.ForeColor = Muted;
                _profileNote.Text = "Custom profile follows the F1 settings tab, including Console profile. DLSS and Frame Generation need the NVIDIA SDK above.";
                return;
            }
            if (profile != null && profile.IsDlss)
            {
                _profileNote.ForeColor = Color.FromArgb(246, 184, 96);
                _profileNote.Text = HasDlss(NvidiaSdkRoot)
                    ? "Experimental: this Series X DLSS path can show a black or unlit world. Confirm before launching."
                    : "Choose the user-provided NVIDIA SDK root above; Series X DLSS remains experimental.";
            }
            else
            {
                _profileNote.ForeColor = Muted;
                _profileNote.Text = "Choose the user-provided NVIDIA SDK root above to enable DLSS and Frame Generation.";
            }
        }

        private LaunchProfile SelectedProfile
        {
            get { return _profile.SelectedItem as LaunchProfile; }
        }

        private string PipelineWarmScope
        {
            get { return _fullWarm.Checked ? "all known" : "previously used"; }
        }

        private string DataDirectory
        {
            get
            {
                string path = Environment.GetEnvironmentVariable("LEONIDA_DATA_DIR");
                return String.IsNullOrEmpty(path) ? Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "victory", "data") : path;
            }
        }

        private string CacheDirectory
        {
            get
            {
                string path = Environment.GetEnvironmentVariable("LEONIDA_CACHE_DIR");
                return String.IsNullOrEmpty(path) ? Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Leonida", "cache-nvidia-2") : path;
            }
        }

        private static bool RuntimeSupportsDlss
        {
            get
            {
#if MANDY_RUNTIME_DLSS
                return true;
#else
                return false;
#endif
            }
        }

        private static string DlssDirectory(string sdkRoot)
        {
            string path = Environment.GetEnvironmentVariable("LEONIDA_DLSS_DIR");
            if (!String.IsNullOrEmpty(path) && File.Exists(Path.Combine(path, "nvngx_dlss.dll")))
                return path;
            if (String.IsNullOrEmpty(sdkRoot))
                return null;
            path = Path.Combine(sdkRoot, "DLSS", "lib", "Windows_x86_64", "rel");
            return File.Exists(Path.Combine(path, "nvngx_dlss.dll")) ? path : null;
        }

        private static string StreamlineDirectory(string sdkRoot)
        {
            string path = Environment.GetEnvironmentVariable("LEONIDA_STREAMLINE_DIR");
            if (!String.IsNullOrEmpty(path) && File.Exists(Path.Combine(path, "sl.interposer.dll")))
                return path;
            if (String.IsNullOrEmpty(sdkRoot))
                return null;
            path = Path.Combine(sdkRoot, "Streamline", "bin", "x64");
            return File.Exists(Path.Combine(path, "sl.interposer.dll")) ? path : null;
        }

        private static bool HasDlss(string sdkRoot)
        {
            return RuntimeSupportsDlss && !String.IsNullOrEmpty(DlssDirectory(sdkRoot));
        }

        private static bool HasStreamline(string sdkRoot)
        {
            return !String.IsNullOrEmpty(StreamlineDirectory(sdkRoot));
        }

        private static string RuntimeExecutable(string gameExe)
        {
            string besideLauncher = Path.Combine(LauncherDirectory, "victory.exe");
            if (File.Exists(besideLauncher))
                return besideLauncher;
            string gameDir = Path.GetDirectoryName(gameExe);
            return String.IsNullOrEmpty(gameDir) ? String.Empty : Path.Combine(gameDir, "victory.exe");
        }

        private static PrecompilePlan ChoosePrecompileJobs()
        {
            int logicalProcessors = Math.Max(1, Environment.ProcessorCount);
            int cpuLimit = Math.Max(1, Math.Min(128, logicalProcessors - 1));
            MemoryStatus memory = new MemoryStatus();
            memory.Length = (uint)Marshal.SizeOf(typeof(MemoryStatus));
            if (!GlobalMemoryStatusEx(ref memory))
            {
                return new PrecompilePlan
                {
                    Jobs = 1,
                    CpuLimit = cpuLimit,
                    MemoryLimit = 1,
                    Warning = "Could not read available RAM; using one safe precompile worker."
                };
            }

            ulong reserve = memory.TotalPhysical / 5;
            ulong minimumReserve = 4UL * GiB;
            if (reserve < minimumReserve)
                reserve = minimumReserve;
            ulong budget = memory.AvailablePhysical > reserve
                ? memory.AvailablePhysical - reserve
                : 0;
            ulong memoryLimitValue = budget / MemoryPerWorker;
            int memoryLimit = memoryLimitValue > 128 ? 128 : (int)memoryLimitValue;
            if (memoryLimit < 1)
                memoryLimit = 1;

            return new PrecompilePlan
            {
                Jobs = Math.Min(cpuLimit, memoryLimit),
                CpuLimit = cpuLimit,
                MemoryLimit = memoryLimit,
                AvailableGiB = memory.AvailablePhysical / (double)GiB,
                ReserveGiB = reserve / (double)GiB
            };
        }

        private static string DescribeJobPlan(PrecompilePlan plan)
        {
            if (!String.IsNullOrEmpty(plan.Warning))
                return "Automatic precompile jobs: 1. " + plan.Warning;
            return String.Format(System.Globalization.CultureInfo.InvariantCulture,
                "Automatic precompile jobs: {0} (CPU cap {1}; RAM cap {2}; {3:F1} GiB free, reserve {4:F1} GiB, budget 1.5 GiB per worker).",
                plan.Jobs, plan.CpuLimit, plan.MemoryLimit, plan.AvailableGiB, plan.ReserveGiB);
        }

        private string EmbeddedScriptPath
        {
            get
            {
                return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                    "MandyUpdateLauncher", "scripts", "play-nvidia.ps1");
            }
        }

        private string MenuSettingsFile
        {
            get
            {
                return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                    "MandyUpdateLauncher", "leonida-settings.txt");
            }
        }

        private void LoadF1Settings()
        {
            Dictionary<string, string> saved = new Dictionary<string, string>(StringComparer.Ordinal);
            if (File.Exists(MenuSettingsFile))
            {
                foreach (string line in File.ReadAllLines(MenuSettingsFile, Encoding.UTF8))
                {
                    int split = line.IndexOf('=');
                    if (split <= 0)
                        continue;
                    string key = line.Substring(0, split).Trim();
                    if (key.StartsWith("LEONIDA_", StringComparison.Ordinal))
                        saved[key] = line.Substring(split + 1).Trim();
                }
            }

            foreach (F1Setting setting in _f1Settings)
            {
                ComboBox combo = _f1Controls[setting.Key];
                string value;
                if (!saved.TryGetValue(setting.Key, out value))
                {
                    SelectDefault(combo);
                    continue;
                }
                bool selected = false;
                for (int i = 0; i < combo.Items.Count; i++)
                {
                    F1Option option = (F1Option)combo.Items[i];
                    if (option.Value != null && String.Equals(option.Value, value, StringComparison.Ordinal))
                    {
                        combo.SelectedIndex = i;
                        selected = true;
                        break;
                    }
                }
                if (!selected)
                    SelectDefault(combo);
            }
        }

        private void SelectDefault(ComboBox combo)
        {
            for (int i = 0; i < combo.Items.Count; i++)
            {
                if (((F1Option)combo.Items[i]).Value == null)
                {
                    combo.SelectedIndex = i;
                    return;
                }
            }
            combo.SelectedIndex = 0;
        }

        private void SaveF1Settings()
        {
            HashSet<string> known = new HashSet<string>(StringComparer.Ordinal);
            foreach (F1Setting setting in _f1Settings)
                known.Add(setting.Key);

            List<string> lines = new List<string>();
            if (File.Exists(MenuSettingsFile))
            {
                foreach (string line in File.ReadAllLines(MenuSettingsFile, Encoding.UTF8))
                {
                    int split = line.IndexOf('=');
                    string key = split > 0 ? line.Substring(0, split).Trim() : String.Empty;
                    if (!known.Contains(key))
                        lines.Add(line);
                }
            }
            else
            {
                lines.Add("# Saved by Mandy launcher; blank/default choices follow the selected launch profile.");
            }

            foreach (F1Setting setting in _f1Settings)
            {
                ComboBox combo = _f1Controls[setting.Key];
                F1Option option = combo.SelectedItem as F1Option;
                if (option != null && option.Value != null)
                    lines.Add(setting.Key + "=" + option.Value);
            }

            string folder = Path.GetDirectoryName(MenuSettingsFile);
            Directory.CreateDirectory(folder);
            File.WriteAllLines(MenuSettingsFile, lines.ToArray(), new UTF8Encoding(false));
        }

        private void SaveF1SettingsFromButton()
        {
            try
            {
                SaveSettings();
                SaveF1Settings();
                AppendOutput("F1 launcher settings saved to " + MenuSettingsFile);
                _progressStage.Text = "F1 settings saved. They will be applied at the next launch.";
            }
            catch (IOException ex)
            {
                MessageBox.Show(this, ex.Message, "Could not save F1 settings", MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
            }
            catch (UnauthorizedAccessException ex)
            {
                MessageBox.Show(this, ex.Message, "Could not save F1 settings", MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
            }
        }

        private void ResetF1Settings()
        {
            DialogResult result = MessageBox.Show(this,
                "This clears all saved F1 overrides, including choices saved in-game. The selected launch profile, " +
                "launcher paths, precompile options, and shader caches will not change.\r\n\r\nContinue?",
                "Reset F1 settings", MessageBoxButtons.YesNo, MessageBoxIcon.Question);
            if (result != DialogResult.Yes)
                return;

            foreach (ComboBox combo in _f1Controls.Values)
                SelectDefault(combo);
            SaveF1SettingsFromButton();
        }

        private bool ValidateSetup(bool forDlss, out string error)
        {
            error = null;
            string game = _gamePath.Text.Trim();
            string gameDir = Path.GetDirectoryName(game);
            if (!File.Exists(game))
                error = "Choose a valid game_scarlett_master.exe.";
            else if (String.IsNullOrEmpty(gameDir))
                error = "Choose the game executable using its full path.";
            else if (!File.Exists(RuntimeExecutable(game)))
                error = "Place the portable victory.exe beside the launcher or game executable.";
            else if (forDlss && !HasDlss(NvidiaSdkRoot))
                error = "DLSS needs a DLSS-enabled Mandy runtime and user-provided NVIDIA DLSS files. Choose the NVIDIA SDK root.";
            return error == null;
        }

        private void StartScript(bool dryRun)
        {
            if (_process != null && !_process.HasExited)
            {
                MessageBox.Show(this, "A Mandy launch is already running.", "Mandy Update Launcher",
                    MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            LaunchProfile profile = SelectedProfile;
            string error = null;
            if (profile == null || !ValidateSetup(profile.IsDlss, out error))
            {
                MessageBox.Show(this, error ?? "Choose a launch profile.", "Mandy Update Launcher",
                    MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            if (!dryRun && profile.IsDlss)
            {
                DialogResult answer = MessageBox.Show(this,
                    "Series X DLSS is experimental in this build and may leave the world black or unlit.\n\nContinue anyway?",
                    "Experimental DLSS profile", MessageBoxButtons.YesNo, MessageBoxIcon.Warning);
                if (answer != DialogResult.Yes)
                    return;
            }

            PrecompilePlan jobPlan = ChoosePrecompileJobs();
            _precompileJobs = jobPlan.Jobs;
            string jobSummary = DescribeJobPlan(jobPlan);
            _outputTabs.SelectedIndex = 1;
            _progressStage.Text = jobSummary;
            AppendOutput(jobSummary);
            try
            {
                SaveSettings();
                SaveF1Settings();
            }
            catch (IOException ex)
            {
                MessageBox.Show(this, ex.Message, "Could not save launcher settings", MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
                return;
            }
            catch (UnauthorizedAccessException ex)
            {
                MessageBox.Show(this, ex.Message, "Could not save launcher settings", MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
                return;
            }
            string script;
            try
            {
                script = InstallEmbeddedScript();
            }
            catch (IOException ex)
            {
                MessageBox.Show(this, ex.Message, "Could not prepare Mandy", MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
                return;
            }
            catch (UnauthorizedAccessException ex)
            {
                MessageBox.Show(this, ex.Message, "Could not prepare Mandy", MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
                return;
            }

            List<string> args = BuildScriptArgs(profile, dryRun);
            List<string> command = new List<string>
            {
                "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script
            };
            command.AddRange(args);
            string powershell = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.System),
                "WindowsPowerShell", "v1.0", "powershell.exe");
            if (!File.Exists(powershell))
                powershell = "powershell.exe";

            ProcessStartInfo info = new ProcessStartInfo();
            info.FileName = powershell;
            info.Arguments = JoinQuoted(command);
            string gameDir = Path.GetDirectoryName(_gamePath.Text.Trim());
            info.WorkingDirectory = gameDir;
            info.UseShellExecute = false;
            info.CreateNoWindow = true;
            info.RedirectStandardOutput = true;
            info.RedirectStandardError = true;
            info.StandardOutputEncoding = Encoding.UTF8;
            info.StandardErrorEncoding = Encoding.UTF8;
            info.EnvironmentVariables["LEONIDA_GAME_DIR"] = gameDir;
            info.EnvironmentVariables["LEONIDA_DATA_DIR"] = DataDirectory;
            info.EnvironmentVariables["LEONIDA_CACHE_DIR"] = CacheDirectory;
            info.EnvironmentVariables["LEONIDA_CONFIG"] = String.Empty;
            info.EnvironmentVariables["LEONIDA_PORTABLE_DLSS"] = RuntimeSupportsDlss ? "1" : "0";

            AppendOutput(dryRun ? "Checking setup (no game will start)..." : "Starting Mandy...");
            AppendOutput("Profile: " + profile.Name);
            _isDryRun = dryRun;
            _launch.Enabled = false;
            _check.Enabled = false;
            _stop.Enabled = !dryRun;
            _progress.Style = ProgressBarStyle.Marquee;
            _progress.MarqueeAnimationSpeed = 24;
            _progress.Visible = true;
            _status.Text = dryRun ? "Checking launcher configuration..." : "Preparing the game...";

            try
            {
                Process process = new Process();
                process.StartInfo = info;
                process.EnableRaisingEvents = true;
                process.OutputDataReceived += OnProcessOutput;
                process.ErrorDataReceived += OnProcessOutput;
                process.Exited += delegate { OnProcessExited(process); };
                _process = process;
                process.Start();
                process.BeginOutputReadLine();
                process.BeginErrorReadLine();
            }
            catch (System.ComponentModel.Win32Exception ex)
            {
                _process = null;
                _launch.Enabled = true;
                _check.Enabled = true;
                _stop.Enabled = false;
                _progress.Visible = false;
                _progressStage.Text = "Could not start PowerShell.";
                _status.Text = "Could not start PowerShell.";
                AppendOutput("ERROR: " + ex.Message);
                MessageBox.Show(this, ex.Message, "Could not start Mandy", MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
            }
            catch (InvalidOperationException ex)
            {
                _process = null;
                _launch.Enabled = true;
                _check.Enabled = true;
                _stop.Enabled = false;
                _progress.Visible = false;
                _progressStage.Text = "Could not start PowerShell.";
                _status.Text = "Could not start PowerShell.";
                AppendOutput("ERROR: " + ex.Message);
                MessageBox.Show(this, ex.Message, "Could not start Mandy", MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
            }
            catch (ArgumentException ex)
            {
                _process = null;
                _launch.Enabled = true;
                _check.Enabled = true;
                _stop.Enabled = false;
                _progress.Visible = false;
                _progressStage.Text = "Could not start PowerShell.";
                _status.Text = "Could not start PowerShell.";
                AppendOutput("ERROR: " + ex.Message);
                MessageBox.Show(this, ex.Message, "Could not start Mandy", MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
            }
        }

        private List<string> BuildScriptArgs(LaunchProfile profile, bool dryRun)
        {
            List<string> args = new List<string>();
            args.Add("-Exe");
            args.Add(_gamePath.Text.Trim());
            args.Add("-RuntimeExe");
            args.Add(RuntimeExecutable(_gamePath.Text.Trim()));
            args.Add("-MenuFile");
            args.Add(MenuSettingsFile);
            args.Add("-Jobs");
            args.Add(_precompileJobs.ToString(System.Globalization.CultureInfo.InvariantCulture));
            if (!profile.UsesF1Settings)
                args.Add("-SeriesX");
            if (!String.IsNullOrEmpty(profile.Resolution))
            {
                args.Add("-Resolution");
                args.Add(profile.Resolution);
            }
            if (!String.IsNullOrEmpty(profile.Lowest))
            {
                args.Add("-Lowest");
                args.Add(profile.Lowest);
            }
            if (profile.IsDlss)
            {
                args.Add("-Dlss");
                args.Add(profile.DlssMode);
            }
            string dlssDirectory = DlssDirectory(NvidiaSdkRoot);
            if (!String.IsNullOrEmpty(dlssDirectory))
            {
                args.Add("-DlssDir");
                args.Add(dlssDirectory);
            }
            string streamlineDirectory = StreamlineDirectory(NvidiaSdkRoot);
            if (!String.IsNullOrEmpty(streamlineDirectory))
            {
                args.Add("-StreamlineDir");
                args.Add(streamlineDirectory);
            }
            if (dryRun || !_precompile.Checked)
                args.Add("-NoPrecompile");
            else
                args.Add(_fullWarm.Checked ? "-PrecompileAll" : "-PrecompileUsed");
            if (dryRun)
                args.Add("-DryRun");
            else if (_writeLog.Checked)
                args.Add("-Log");
            return args;
        }

        private string InstallEmbeddedScript()
        {
            string resourceName = "MandyUpdateLauncher.play-nvidia.ps1";
            using (Stream stream = Assembly.GetExecutingAssembly().GetManifestResourceStream(resourceName))
            {
                if (stream == null)
                    throw new IOException("The portable launcher is missing its embedded runtime script.");
                using (MemoryStream buffer = new MemoryStream())
                {
                    stream.CopyTo(buffer);
                    byte[] content = buffer.ToArray();
                    string folder = Path.GetDirectoryName(EmbeddedScriptPath);
                    Directory.CreateDirectory(folder);
                    File.WriteAllBytes(EmbeddedScriptPath, content);
                }
            }
            Directory.CreateDirectory(Path.GetDirectoryName(MenuSettingsFile));
            return EmbeddedScriptPath;
        }

        private static string JoinQuoted(IEnumerable<string> args)
        {
            List<string> quoted = new List<string>();
            foreach (string arg in args)
                quoted.Add(QuoteArgument(arg));
            return String.Join(" ", quoted.ToArray());
        }

        private static string QuoteArgument(string value)
        {
            StringBuilder result = new StringBuilder();
            result.Append('"');
            int slashes = 0;
            foreach (char c in value)
            {
                if (c == '\\')
                {
                    slashes++;
                }
                else if (c == '"')
                {
                    result.Append('\\', slashes * 2 + 1);
                    result.Append('"');
                    slashes = 0;
                }
                else
                {
                    result.Append('\\', slashes);
                    slashes = 0;
                    result.Append(c);
                }
            }
            result.Append('\\', slashes * 2);
            result.Append('"');
            return result.ToString();
        }

        private void OnProcessOutput(object sender, DataReceivedEventArgs e)
        {
            if (e.Data == null || IsDisposed)
                return;
            try
            {
                BeginInvoke((MethodInvoker)delegate { AppendOutput(e.Data); });
            }
            catch (InvalidOperationException)
            {
            }
        }

        private void OnProcessExited(Process process)
        {
            int code;
            try
            {
                code = process.ExitCode;
            }
            catch (InvalidOperationException)
            {
                code = -1;
            }
            if (IsDisposed)
                return;
            try
            {
                BeginInvoke((MethodInvoker)delegate
                {
                    AppendOutput("Launcher process exited with code " + code + ".");
                    if (Object.ReferenceEquals(_process, process))
                    {
                        _process.Dispose();
                        _process = null;
                    }
                    _launch.Enabled = true;
                    _check.Enabled = true;
                    _stop.Enabled = false;
                    _progress.Style = ProgressBarStyle.Continuous;
                    _progress.MarqueeAnimationSpeed = 0;
                    _progress.Visible = true;
                    if (code == 0)
                        _progress.Value = _progress.Maximum;
                    _progressStage.Text = code == 0
                        ? (_isDryRun ? "Setup check complete." : "Game closed; launch sequence complete.")
                        : "Launch failed; see the Full log tab.";
                    _status.Text = code == 0 ? (_isDryRun ? "Setup check complete." : "Mandy process exited.")
                        : "Launcher exited with an error; see output above.";
                });
            }
            catch (InvalidOperationException)
            {
            }
        }

        private void AppendOutput(string line)
        {
            if (_output.TextLength > 800000)
                _output.Clear();
            _output.AppendText(line + Environment.NewLine);
            _output.SelectionStart = _output.TextLength;
            _output.ScrollToCaret();
            if (IsProgressOutput(line))
            {
                if (_progressOutput.TextLength > 800000)
                    _progressOutput.Clear();
                _progressOutput.AppendText(line + Environment.NewLine);
                _progressOutput.SelectionStart = _progressOutput.TextLength;
                _progressOutput.ScrollToCaret();
            }
            UpdateProgress(line);
        }

        private static bool IsProgressOutput(string line)
        {
            return line.IndexOf("Automatic precompile", StringComparison.OrdinalIgnoreCase) >= 0
                || line.IndexOf("automatic workers", StringComparison.OrdinalIgnoreCase) >= 0
                || line.IndexOf("Precompiling", StringComparison.OrdinalIgnoreCase) >= 0
                || line.IndexOf("warm-up", StringComparison.OrdinalIgnoreCase) >= 0
                || line.IndexOf("shaders in the cache", StringComparison.OrdinalIgnoreCase) >= 0
                || line.IndexOf("do not translate", StringComparison.OrdinalIgnoreCase) >= 0
                || line.IndexOf("hashes asked", StringComparison.OrdinalIgnoreCase) >= 0
                || line.IndexOf("pipelines known", StringComparison.OrdinalIgnoreCase) >= 0
                || line.IndexOf("pipeline library", StringComparison.OrdinalIgnoreCase) >= 0
                || line.IndexOf("made in", StringComparison.OrdinalIgnoreCase) >= 0
                || line.IndexOf("Starting the game", StringComparison.OrdinalIgnoreCase) >= 0
                || Regex.IsMatch(line, @"^\s*\d+\s+of\s+\d+")
                || line.StartsWith("ERROR", StringComparison.OrdinalIgnoreCase)
                || line.StartsWith("WARNING", StringComparison.OrdinalIgnoreCase);
        }

        private void UpdateProgress(string line)
        {
            if (line.IndexOf("Precompiling shaders", StringComparison.OrdinalIgnoreCase) >= 0)
            {
                _progress.Style = ProgressBarStyle.Marquee;
                _progress.MarqueeAnimationSpeed = 24;
                _progress.Value = 0;
                _progressStage.Text = "Translating the game's shaders...";
                _status.Text = "Precompiling game shaders...";
                return;
            }
            if (line.IndexOf("shaders so far", StringComparison.OrdinalIgnoreCase) >= 0)
            {
                _progress.Style = ProgressBarStyle.Marquee;
                _progressStage.Text = "Shader translation: " + line.Trim();
                _status.Text = "Precompiling game shaders...";
                return;
            }
            if (line.IndexOf("shaders in the cache", StringComparison.OrdinalIgnoreCase) >= 0
                || line.IndexOf("do not translate", StringComparison.OrdinalIgnoreCase) >= 0
                || line.IndexOf("hashes asked", StringComparison.OrdinalIgnoreCase) >= 0)
            {
                _progress.Style = ProgressBarStyle.Continuous;
                _progress.MarqueeAnimationSpeed = 0;
                _progress.Value = _progress.Maximum;
                _progressStage.Text = "Shader pass: " + line.Trim();
                return;
            }
            if (line.IndexOf("Precompiling", StringComparison.OrdinalIgnoreCase) >= 0
                && line.IndexOf("pipelines", StringComparison.OrdinalIgnoreCase) >= 0)
            {
                _progress.Style = ProgressBarStyle.Marquee;
                _progress.MarqueeAnimationSpeed = 24;
                _progressStage.Text = "Compiling " + PipelineWarmScope + " GPU pipelines...";
                _status.Text = "Precompiling " + PipelineWarmScope + " pipelines...";
                return;
            }

            Match planned = Regex.Match(line, @"(?<total>\d+)\s+to make");
            if (line.IndexOf("pipelines known", StringComparison.OrdinalIgnoreCase) >= 0)
            {
                int total;
                if (planned.Success && Int32.TryParse(planned.Groups["total"].Value, out total))
                {
                    SetProgressRange(total, 0);
                    _progressStage.Text = "Pipelines queued: " + total.ToString("N0")
                        + ". " + line.Trim();
                }
                else
                {
                    _progress.Style = ProgressBarStyle.Marquee;
                    _progressStage.Text = line.Trim();
                }
                _status.Text = "Precompiling " + PipelineWarmScope + " pipelines...";
                return;
            }

            Match count = Regex.Match(line, @"^\s*(?<done>\d+)\s+of\s+(?<total>\d+)");
            int done;
            int countTotal;
            if (count.Success
                && Int32.TryParse(count.Groups["done"].Value, out done)
                && Int32.TryParse(count.Groups["total"].Value, out countTotal))
            {
                SetProgressRange(countTotal, done);
                _progressStage.Text = "Pipeline progress: " + done.ToString("N0")
                    + " / " + countTotal.ToString("N0") + "  |  " + line.Trim();
                _status.Text = "Precompiling " + PipelineWarmScope + " pipelines...";
                return;
            }

            if (line.IndexOf("made in", StringComparison.OrdinalIgnoreCase) >= 0)
            {
                _progress.Style = ProgressBarStyle.Continuous;
                _progress.MarqueeAnimationSpeed = 0;
                _progress.Value = _progress.Maximum;
                _progressStage.Text = "Pipeline precompile complete: " + line.Trim();
                return;
            }
            if (line.IndexOf("Starting the game", StringComparison.OrdinalIgnoreCase) >= 0)
            {
                _progress.Style = ProgressBarStyle.Continuous;
                _progress.MarqueeAnimationSpeed = 0;
                _progress.Value = _progress.Maximum;
                _progressStage.Text = "Precompile finished; starting the game...";
                _status.Text = "Starting game...";
            }
        }

        private void SetProgressRange(int total, int done)
        {
            int maximum = Math.Max(1, total);
            _progress.Style = ProgressBarStyle.Continuous;
            _progress.MarqueeAnimationSpeed = 0;
            _progress.Value = 0;
            _progress.Maximum = maximum;
            _progress.Value = Math.Min(Math.Max(0, done), maximum);
        }

        private void StopScript()
        {
            if (_process == null || _process.HasExited)
                return;
            DialogResult answer = MessageBox.Show(this,
                "Stop the Mandy launcher process tree, including the game if it has started?",
                "Stop Mandy", MessageBoxButtons.YesNo, MessageBoxIcon.Warning);
            if (answer != DialogResult.Yes)
                return;
            string taskkill = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.System), "taskkill.exe");
            ProcessStartInfo info = new ProcessStartInfo(taskkill, "/PID " + _process.Id + " /T /F");
            info.UseShellExecute = false;
            info.CreateNoWindow = true;
            try
            {
                using (Process killer = Process.Start(info))
                {
                    if (killer != null)
                        killer.WaitForExit(10000);
                }
            }
            catch (System.ComponentModel.Win32Exception ex)
            {
                AppendOutput("ERROR stopping launch: " + ex.Message);
            }
        }

        private void OpenLogs()
        {
            string folder = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "Leonida", "logs");
            Directory.CreateDirectory(folder);
            Process.Start("explorer.exe", QuoteArgument(folder));
        }

        private void OnFormClosing(object sender, FormClosingEventArgs e)
        {
            if (_process != null && !_process.HasExited)
            {
                DialogResult answer = MessageBox.Show(this,
                    "Mandy is still running. Close this launcher and leave Mandy running?",
                    "Mandy Update Launcher", MessageBoxButtons.YesNo, MessageBoxIcon.Question);
                if (answer != DialogResult.Yes)
                {
                    e.Cancel = true;
                    return;
                }
            }
            try
            {
                SaveSettings();
                SaveF1Settings();
            }
            catch (IOException ex)
            {
                e.Cancel = true;
                MessageBox.Show(this, ex.Message, "Could not save launcher settings", MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
            }
            catch (UnauthorizedAccessException ex)
            {
                e.Cancel = true;
                MessageBox.Show(this, ex.Message, "Could not save launcher settings", MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
            }
        }
    }
}
