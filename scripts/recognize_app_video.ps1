[CmdletBinding(DefaultParameterSetName = 'Video')]
param(
    [Parameter(Mandatory, ParameterSetName = 'Video')][string]$Video,
    [Parameter(Mandatory, ParameterSetName = 'Live')][long]$WindowHandle,
    [switch]$Stream,
    [string]$InitialHand,
    [ValidateRange(0, 3)][int]$Declarer,
    [string]$Profile,
    [string]$CalibrationVideo,
    [ValidateRange(0, 3)][int]$Lead,
    [double]$ScanUntil,
    [double]$ScanFrom = 0,
    [ValidateSet('EICHEL', 'GRAS', 'SCHELLEN')][string]$CalledSuit,
    [switch]$ReadBid,
    [switch]$ObserveOpponentBid,
    [string]$Python
)

$ErrorActionPreference = 'Stop'
if (-not $Profile) { $Profile = Join-Path $PSScriptRoot 'app_video_game3.json' }
Add-Type -AssemblyName PresentationCore, WindowsBase
$config = Get-Content -Raw -LiteralPath $Profile | ConvertFrom-Json
$live = $PSCmdlet.ParameterSetName -eq 'Live'
$sourceName = if ($live) { 'live' } else { 'video' }
$streamStates = $Stream -or $live
if ($live -and (-not $CalibrationVideo -or (-not $CalledSuit -and -not $ReadBid -and -not $ObserveOpponentBid))) {
    throw 'Live mode requires -CalibrationVideo and a contract (-CalledSuit or -ReadBid).'
}
if (-not $live) { $videoPath = (Resolve-Path -LiteralPath $Video).Path }
$initialCards = @()
$handSource = 'unknown'
$knownDeclarer = $null
if ($PSBoundParameters.ContainsKey('Declarer')) { $knownDeclarer = $Declarer }
if ($InitialHand) {
    $initialCards = @($InitialHand.Trim().ToUpperInvariant() -split '[,\s]+' | Where-Object { $_ })
    if ($initialCards.Count -ne 8 -or @($initialCards | Sort-Object -Unique).Count -ne 8 -or
        @($initialCards | Where-Object { $_ -notmatch '^(EICHEL|GRAS|HERZ|SCHELLEN):(SEVEN|EIGHT|NINE|TEN|UNTER|OBER|KING|ACE)$' }).Count) {
        throw '-InitialHand must contain eight distinct cards as SUIT:RANK.'
    }
    $handSource = 'given_initial_hand'
}
if ($streamStates) { . (Join-Path $PSScriptRoot 'app_video_live.ps1') }
if ($live) { Initialize-AppCapture }
$crossSeat = [bool]$CalibrationVideo
if ($crossSeat) {
    if (-not $PSBoundParameters.ContainsKey('Lead')) { throw 'Specify the starting seat with -Lead.' }
    $calibrationPath = (Resolve-Path -LiteralPath $CalibrationVideo).Path
    $config.leads = @($Lead)
}
if ($ReadBid -and -not $crossSeat) { throw '-ReadBid requires -CalibrationVideo.' }
$useTrickEngine = $crossSeat -and ([bool]$CalledSuit -or $ReadBid)
if ($useTrickEngine -and -not $Python) {
    $Python = Join-Path $PSScriptRoot '../.venv/Scripts/python.exe'
}
$gameTypeForTricks = 'SAUSPIEL'
$calledSuitForTricks = $CalledSuit
$trumpSuit = $null
$trickLimit = if ($useTrickEngine -or $ObserveOpponentBid) { 8 } else { $config.leads.Count }
if ($live) { $config.scan_until = 600 }
if ($PSBoundParameters.ContainsKey('ScanUntil')) { $config.scan_until = $ScanUntil }

# Center and rotation of the card after it has settled at each seat.
$seatTransforms = @(
    @{ x = 1011; y = 541; angle = 85; edge = @(1139, 452, 11, 12) }
    @{ x = 934; y = 566; angle = 6; edge = @(973, 432, 13, 11); outerEdge = @(864, 671, 13, 12) }
    @{ x = 830; y = 541; angle = -86; edge = @(690, 451, 12, 12) }
    @{ x = 902; y = 499; angle = -5; edge = @(825, 353, 13, 10) }
)

Add-Type -TypeDefinition @"
using System;

public static class AppCardDistance
{
    public static double Normalized(byte[] a, byte[] b, bool allowFlip)
    {
        if (allowFlip)
            return Math.Min(VisibleDistance(a, b, false), VisibleDistance(a, b, true));

        int normal = 0;

        for (int i = 0; i < a.Length; i += 4)
        {

            for (int channel = 0; channel < 3; channel++)
            {
                normal += Math.Abs(a[i + channel] - b[i + channel]);
            }
        }
        return normal / (a.Length * 0.75 * 255);
    }

    public sealed class CornerMatch
    {
        public double Distance = 1.0;
        public double Rank = 1.0;
        public double Suit = 1.0;
        public bool HasSymbols;
    }

    public static CornerMatch CompareCorner(byte[] a, byte[] b)
    {
        int size = (int)Math.Sqrt(a.Length / 4);
        var best = new CornerMatch();
        int bestX = 0, bestY = 0;
        for (int dy = -3; dy <= 3; dy++)
            for (int dx = -3; dx <= 3; dx++)
            {
                int sum = 0;
                for (int y = 3; y < size - 3; y++)
                    for (int x = 3; x < size - 3; x++)
                    {
                        int i = (y * size + x) * 4;
                        int j = ((y + dy) * size + x + dx) * 4;
                        for (int channel = 0; channel < 3; channel++)
                            sum += Math.Abs(a[i + channel] - b[j + channel]);
                    }

                double distance = sum / ((size - 6) * (size - 6) * 3.0 * 255)
                    + 0.002 * (Math.Abs(dx) + Math.Abs(dy));
                if (distance < best.Distance)
                {
                    best.Distance = distance;
                    bestX = dx;
                    bestY = dy;
                }
            }

        int rankError = 0, rankInkA = 0, rankInkB = 0;
        int suitError = 0, suitInkA = 0, suitInkB = 0;
        for (int y = 3; y < size - 3; y++)
            for (int x = 3; x < size - 3; x++)
            {
                int i = (y * size + x) * 4;
                int j = ((y + bestY) * size + x + bestX) * 4;
                int highA = Math.Max(a[i], Math.Max(a[i + 1], a[i + 2]));
                int highB = Math.Max(b[j], Math.Max(b[j + 1], b[j + 2]));
                if (y < size / 2)
                {
                    int inkA = Math.Max(0, 170 - highA);
                    int inkB = Math.Max(0, 170 - highB);
                    rankInkA += inkA;
                    rankInkB += inkB;
                    rankError += Math.Abs(inkA - inkB);
                }
                else
                {
                    int lowA = Math.Min(a[i], Math.Min(a[i + 1], a[i + 2]));
                    int lowB = Math.Min(b[j], Math.Min(b[j + 1], b[j + 2]));
                    suitInkA += highA - lowA;
                    suitInkB += highB - lowB;
                    for (int channel = 0; channel < 3; channel++)
                        suitError += Math.Abs((a[i + channel] - lowA) - (b[j + channel] - lowB));
                }
            }

        best.Rank = rankError / Math.Max(1.0, rankInkA + rankInkB);
        best.Suit = suitError / Math.Max(1.0, 2 * (suitInkA + suitInkB));
        best.HasSymbols = Math.Min(rankInkA, rankInkB) >= 400
            && Math.Min(suitInkA, suitInkB) >= 550;
        return best;
    }

    public static double MeanBrightness(byte[] pixels)
    {
        int sum = 0;
        foreach (byte value in pixels)
            sum += value;
        return (double)sum / pixels.Length;
    }

    public static string ButtonColor(byte[] pixels)
    {
        double red = 0, green = 0, blue = 0;
        for (int i = 0; i < pixels.Length; i += 4)
        {
            blue += pixels[i];
            green += pixels[i + 1];
            red += pixels[i + 2];
        }
        double count = pixels.Length / 4;
        red /= count;
        green /= count;
        blue /= count;
        if (red > 185 && green > 105 && green < red && blue < 120)
            return "orange";
        if (green > red * 1.06 && green > blue * 1.2)
            return "green";
        return "other";
    }

    public static bool HasWhiteBorder(byte[] pixels)
    {
        int white = 0;
        for (int i = 0; i < pixels.Length; i += 4)
        {
            int min = Math.Min(pixels[i], Math.Min(pixels[i + 1], pixels[i + 2]));
            int max = Math.Max(pixels[i], Math.Max(pixels[i + 1], pixels[i + 2]));
            if (min >= 188 && max - min <= 40)
                white++;
        }
        return white >= pixels.Length / 10;
    }

    private static double VisibleDistance(byte[] a, byte[] b, bool flip)
    {
        int size = (int)Math.Sqrt(a.Length / 4);
        double best = double.PositiveInfinity;
        for (int dy = -2; dy <= 2; dy++)
            for (int dx = -2; dx <= 2; dx++)
                best = Math.Min(best, AlignedDistance(a, b, size, dx, dy, flip));
        return best;
    }

    private static double AlignedDistance(byte[] a, byte[] b, int size, int dx, int dy, bool flip)
    {
        // Compare the two ends individually so an overlay need not hide the card.
        int top = 0;
        int bottom = 0;
        const int border = 2;
        for (int y = border; y < size - border; y++)
            for (int x = border; x < size - border; x++)
            {
                int i = (y * size + x) * 4;
                int j = ((y + dy) * size + x + dx) * 4;
                if (flip)
                    j = b.Length - 4 - j;
                int difference = 0;
                for (int channel = 0; channel < 3; channel++)
                    difference += Math.Abs(a[i + channel] - b[j + channel]);

                if (y < size / 2)
                    top += difference;
                else
                    bottom += difference;
            }
        int width = size - 2 * border;
        double score = (0.8 * Math.Min(top, bottom) + 0.2 * Math.Max(top, bottom))
            / (width * width * 0.5 * 3 * 255);
        return score + 0.004 * (Math.Abs(dx) + Math.Abs(dy));
    }
}
"@

function Wait-Frame([int]$Milliseconds) {
    $frame = New-Object Windows.Threading.DispatcherFrame
    $timer = New-Object Windows.Threading.DispatcherTimer
    $timer.Interval = [TimeSpan]::FromMilliseconds($Milliseconds)
    $timer.Add_Tick({ $frame.Continue = $false })
    $timer.Start()
    try { [Windows.Threading.Dispatcher]::PushFrame($frame) }
    finally { $timer.Stop() }
}

function Read-VideoFrame($Player) {
    $visual = New-Object Windows.Media.DrawingVisual
    $drawing = $visual.RenderOpen()
    $drawing.DrawVideo($Player, [Windows.Rect]::new(0, 0, $config.width, $config.height))
    $drawing.Close()
    $frame = [Windows.Media.Imaging.RenderTargetBitmap]::new(
        $config.width, $config.height, 96, 96, [Windows.Media.PixelFormats]::Pbgra32
    )
    $frame.Render($visual)
    $frame.Freeze()
    return $frame
}

function Draw-Source($Drawing, $Source, $Rectangle) {
    if ($Source -is [Windows.Media.ImageSource]) {
        $Drawing.DrawImage($Source, $Rectangle)
    } else {
        $Drawing.DrawVideo($Source, $Rectangle)
    }
}

function Read-Patch($Frame, $Box, $Pose) {
    $x, $y, $width, $height = $Box
    $size = 24
    $scaleX = $size / $width
    $scaleY = $size / $height
    $visual = New-Object Windows.Media.DrawingVisual
    $drawing = $visual.RenderOpen()
    if ($Pose) {
        $matrix = [Windows.Media.Matrix]::Identity
        $matrix.Translate(-$Pose.x, -$Pose.y)
        $matrix.Rotate(-$Pose.angle)
        $matrix.Scale($scaleX, $scaleY)
        $matrix.Translate($size / 2, $size / 2)
        $drawing.PushTransform([Windows.Media.MatrixTransform]::new($matrix))
        Draw-Source $drawing $Frame ([Windows.Rect]::new(0, 0, $config.width, $config.height))
        $drawing.Pop()
    } else {
        Draw-Source $drawing $Frame ([Windows.Rect]::new(
            -$x * $scaleX, -$y * $scaleY,
            $config.width * $scaleX, $config.height * $scaleY
        ))
    }
    $drawing.Close()
    $bitmap = [Windows.Media.Imaging.RenderTargetBitmap]::new(
        $size, $size, 96, 96, [Windows.Media.PixelFormats]::Pbgra32
    )
    $bitmap.Render($visual)
    $pixels = New-Object byte[] ($size * $size * 4)
    $bitmap.CopyPixels($pixels, $size * 4, 0)
    return ,$pixels
}

# Stationary background patches under the previous-trick preview, away from cards.
$previewBoxes = @(@(610, 257, 28, 20), @(1115, 246, 24, 18))

function Read-BidMenu($Player) {
    $types = @('SAUSPIEL', 'WENZ', 'SOLO')
    $header = @(555, 805, 1040 | ForEach-Object {
        [AppCardDistance]::ButtonColor((Read-Patch $Player @($_, 313, 9, 5)))
    })
    if (@($header | Where-Object { $_ -in 'green', 'orange' }).Count -ne 3) {
        return $null
    }
    $gameType = $types[[array]::IndexOf($header, 'orange')]
    if ('orange' -notin $header) { $gameType = $null }
    $suit = $null
    if ($gameType -in 'SAUSPIEL', 'SOLO') {
        if ($gameType -eq 'SAUSPIEL') {
            $suits = @('EICHEL', 'GRAS', 'SCHELLEN')
            $buttonPositions = @(548, 729, 908)
        } else {
            $suits = @('EICHEL', 'GRAS', 'HERZ', 'SCHELLEN')
            $buttonPositions = @(548, 685, 820, 970)
        }
        $colors = @($buttonPositions | ForEach-Object {
            [AppCardDistance]::ButtonColor((Read-Patch $Player @($_, 421, 9, 5)))
        })
        if (@($colors | Where-Object { $_ -eq 'orange' }).Count -eq 1) {
            $suit = $suits[[array]::IndexOf($colors, 'orange')]
        }
    }
    $calledSuitInMenu = $null
    $trumpSuitInMenu = $null
    if ($gameType -eq 'SAUSPIEL') { $calledSuitInMenu = $suit }
    if ($gameType -eq 'SOLO') { $trumpSuitInMenu = $suit }

    [pscustomobject]@{
        game_type = $gameType
        called_suit = $calledSuitInMenu
        trump_suit = $trumpSuitInMenu
        can_announce = [AppCardDistance]::ButtonColor((Read-Patch $Player @(984, 630, 9, 5))) -eq 'green'
    }
}

function Read-Corners($Player, $Pose) {
    $corners = [Collections.Generic.List[byte[]]]::new()
    $angle = $Pose.angle * [Math]::PI / 180
    foreach ($end in @(1, -1)) {
        $x = -70 * $end
        $y = -122 * $end
        $cornerPose = @{
            x = $Pose.x + $x * [Math]::Cos($angle) - $y * [Math]::Sin($angle)
            y = $Pose.y + $x * [Math]::Sin($angle) + $y * [Math]::Cos($angle)
            angle = if ($end -eq 1) { $Pose.angle } else { $Pose.angle + 180 }
        }
        $patch = Read-Patch $Player @(0, 0, 44, 66) $cornerPose
        if ([AppCardDistance]::HasWhiteBorder($patch)) { $corners.Add($patch) }
    }
    return ,$corners
}

function Open-Video([string]$Path) {
    $player = New-Object Windows.Media.MediaPlayer
    $player.IsMuted = $true
    $player.Open([uri]$Path)
    $player.Play()
    # Give the decoder time to deliver its first frame before reading dimensions.
    $timeout = [Diagnostics.Stopwatch]::StartNew()
    while ($player.NaturalVideoWidth -eq 0 -and $timeout.Elapsed.TotalSeconds -lt 8) {
        Wait-Frame 50
    }
    if ($player.NaturalVideoWidth -ne $config.width -or $player.NaturalVideoHeight -ne $config.height) {
        $player.Close()
        throw "Video could not be decoded at the resolution specified in the profile."
    }
    return $player
}

$templates = @{}
$cornerTemplates = @{}
if (-not $crossSeat) { $calibrationPath = $videoPath }
$calibration = Open-Video $calibrationPath
$normalizedBox = @(0, 0, 110, 158)
try {
    foreach ($sample in (@($config.templates) + @($config.clear) | Sort-Object time)) {
        $sampleTime = if ($crossSeat -and $null -ne $sample.normalized_time) {
            $sample.normalized_time
        } else {
            $sample.time
        }
        while ($calibration.Position.TotalSeconds -lt $sampleTime) {
            if ($calibration.NaturalDuration.HasTimeSpan -and
                $calibration.Position -ge $calibration.NaturalDuration.TimeSpan) {
                throw 'Video ended before the calibration frame.'
            }
            Wait-Frame 35
        }
        $frame = if ($crossSeat) { Read-VideoFrame $calibration } else { $calibration }
        $patch = if ($crossSeat -and $sample.card) {
            Read-Patch $frame $normalizedBox $seatTransforms[$sample.seat]
        } else {
            Read-Patch $frame $sample.box
        }
        if ($sample.card) {
            $templates[$sample.card] = $patch
            if ($crossSeat) {
                $cornerTemplates[$sample.card] = Read-Corners $frame $seatTransforms[$sample.seat]
            }
        }
        else {
            $clearTemplate = $patch
            $previewBaseline = @($previewBoxes | ForEach-Object {
                [AppCardDistance]::MeanBrightness((Read-Patch $frame $_))
            })
        }
    }
} finally {
    $calibration.Close()
}

$events = [Collections.Generic.List[object]]::new()
$issue = $null
$bid = $null
$bidSelection = $null
$bidGoneSince = $null
$bidMenuEvents = [Collections.Generic.List[object]]::new()
$screenEvents = [Collections.Generic.List[object]]::new()
$previewStart = $null
$lastCandidates = @()
$emptySince = $null
$occupiedSince = $null
$unexpectedOpening = $null
$remainingHand = [Collections.Generic.List[string]]::new()
$remainingHand.AddRange([string[]]$initialCards)
$player = $null
if (-not $live) { $player = Open-Video $videoPath }
$scanClock = [Diagnostics.Stopwatch]::StartNew()
$frameReceivedMs = 0
$time = 0
$lastState = $null
$capturedLiveFrame = $false
try {
    $threshold = if ($crossSeat) { 0.29 } else { $config.threshold }
    $margin = if ($crossSeat) { 0.018 } else { $config.margin }
    if ($crossSeat -and -not $live) { $player.SpeedRatio = 0.65 }
    $trick = 0
    $seat = $config.leads[$trick]
    $awaitingClear = $live
    $awaitingObservedLead = $false
    $observedLead = $null
    $pendingOpponentResponse = [bool]$ObserveOpponentBid
    $candidate = $null
    $consecutive = 0
    while ($time -lt $config.scan_until -and $trick -lt $trickLimit) {
        if ($crossSeat -and -not $live) { Wait-Frame 22 } else { Wait-Frame 45 }
        $time = if ($live) { $scanClock.Elapsed.TotalSeconds } else { $player.Position.TotalSeconds }
        $frameReceivedMs = $scanClock.Elapsed.TotalMilliseconds
        if ($time -ge $config.scan_until) { break }
        if (-not $live -and $player.NaturalDuration.HasTimeSpan -and
            $player.Position -ge $player.NaturalDuration.TimeSpan) { break }
        if ($live) {
            try { $frame = Read-LiveFrame; $capturedLiveFrame = $true }
            catch {
                if (-not $capturedLiveFrame -and $time -lt 35 -and
                    $_.Exception.Message -like '*not in the foreground*') {
                    if ($lastState -ne 'waiting_for_window') {
                        Write-State 'waiting' 'window_not_in_foreground'
                        $lastState = 'waiting_for_window'
                    }
                    continue
                }
                $issue = [pscustomobject]@{
                    reason = 'window_capture_unavailable'
                    message = $_.Exception.Message
                    trick = $trick + 1
                    seat = $seat
                    time_seconds = [Math]::Round($time, 3)
                }
                break
            }
        } else {
            $frame = if ($crossSeat) { Read-VideoFrame $player } else { $player }
        }
        if ($pendingOpponentResponse) {
            Write-State 'waiting' 'opponent_bid_observation_started'
            $pendingOpponentResponse = $false
        }
        if ($ReadBid -and $null -eq $bid) {
            if ($streamStates -and $lastState -ne 'waiting_for_bid') {
                Write-State 'waiting' 'contract_not_observed'
                $lastState = 'waiting_for_bid'
            }
            $menu = Read-BidMenu $frame
            if ($menu) {
                $bidGoneSince = $null
                $previous = if ($bidMenuEvents.Count) { $bidMenuEvents[$bidMenuEvents.Count - 1] }
                if ($null -eq $previous -or $menu.game_type -ne $previous.game_type -or
                    $menu.called_suit -ne $previous.called_suit -or $menu.trump_suit -ne $previous.trump_suit -or $menu.can_announce -ne $previous.can_announce) {
                    $menu | Add-Member NoteProperty time_seconds ([Math]::Round($time, 3))
                    $bidMenuEvents.Add($menu)
                }
                $bidSelection = if ($menu.can_announce -and
                    ($menu.called_suit -or $menu.trump_suit -or $menu.game_type -eq 'WENZ')) {
                    $bidMenuEvents[$bidMenuEvents.Count - 1]
                }
                continue
            }
            if ($null -ne $bidSelection) {
                if ($null -eq $bidGoneSince) { $bidGoneSince = $time }
                if ($time - $bidGoneSince -ge 0.2) {
                    $bid = [pscustomobject]@{
                        game_type = $bidSelection.game_type
                        called_suit = $bidSelection.called_suit
                        trump_suit = $bidSelection.trump_suit
                        selected_at_seconds = ($bidMenuEvents | Where-Object {
                            $_.game_type -eq $bidSelection.game_type -and $_.called_suit -eq $bidSelection.called_suit -and
                            $_.trump_suit -eq $bidSelection.trump_suit
                        } | Select-Object -First 1).time_seconds
                        announce_ready_at_seconds = $bidSelection.time_seconds
                        demonstrated_actions = @(
                            [pscustomobject]@{ action = 'select_game_type'; value = $bidSelection.game_type }
                            if ($bidSelection.called_suit) {
                                [pscustomobject]@{ action = 'select_called_suit'; value = $bidSelection.called_suit }
                            }
                            if ($bidSelection.trump_suit) {
                                [pscustomobject]@{ action = 'select_trump_suit'; value = $bidSelection.trump_suit }
                            }
                            [pscustomobject]@{ action = 'announce'; inferred_from_menu_close = $true }
                        )
                        menu_closed_at_seconds = [Math]::Round($bidGoneSince, 3)
                    }
                    if ($CalledSuit -and $CalledSuit -ne $bid.called_suit) {
                        throw "Detected called suit $($bid.called_suit) differs from -CalledSuit $CalledSuit."
                    }
                    $calledSuitForTricks = $bid.called_suit
                    $trumpSuit = $bid.trump_suit
                    $gameTypeForTricks = $bid.game_type
                    $knownDeclarer = 1
                }
            }
            if ($null -eq $bid) { continue }
        }
        if ($time -lt $ScanFrom) { continue }
        if ($crossSeat) {
            $isPreview = $true
            for ($index = 0; $index -lt $previewBoxes.Count; $index++) {
                $brightness = [AppCardDistance]::MeanBrightness((Read-Patch $frame $previewBoxes[$index]))
                if ($brightness -gt 0.82 * $previewBaseline[$index]) {
                    $isPreview = $false
                    break
                }
            }
            if ($isPreview) {
                if ($null -eq $previewStart) { $previewStart = $time }
                if ($streamStates -and $lastState -ne 'preview') {
                    Write-State 'paused' 'previous_trick_preview'
                    $lastState = 'preview'
                }
                $candidate = $null
                $consecutive = 0
                $emptySince = $null
                $unexpectedOpening = $null
                continue
            }
            if ($null -ne $previewStart) {
                $screenEvents.Add([pscustomobject]@{
                    state = 'previous_trick_preview'
                    start_seconds = [Math]::Round($previewStart, 3)
                    end_seconds = [Math]::Round($time, 3)
                })
                $previewStart = $null
            }
        }
        if ($awaitingObservedLead -and -not $awaitingClear) {
            $visibleLead = @(0..3 | Where-Object {
                [AppCardDistance]::HasWhiteBorder((Read-Patch $frame $seatTransforms[$_].edge))
            })
            if ($visibleLead.Count -ne 1) { $observedLead = $null; continue }
            if ($null -eq $observedLead -or $observedLead.seat -ne $visibleLead[0]) {
                $observedLead = @{ seat = $visibleLead[0]; time = $time }
                continue
            }
            if ($time - $observedLead.time -lt 0.09) { continue }
            $seat = $observedLead.seat
            $awaitingObservedLead = $false
            $observedLead = $null
        }
        if ($streamStates -and -not $awaitingClear) {
            $status = 'waiting'
            $reason = 'opponent_turn'
            if ($seat -eq 1) {
                if ($remainingHand.Count -eq 0) { $reason = 'own_hand_unknown' }
                elseif (-not $useTrickEngine -or $null -eq $knownDeclarer) { $reason = 'contract_unknown' }
                else { $status = 'ready'; $reason = '' }
            }
            $stateKey = "$status|${reason}|$($events.Count)"
            if ($lastState -ne $stateKey) {
                Write-State $status $reason
                $lastState = $stateKey
            }
        }
        if ($crossSeat -and -not $awaitingClear) {
            $emptyDistance = [AppCardDistance]::Normalized((Read-Patch $frame $config.clear.box), $clearTemplate, $false)
            if ($emptyDistance -le $config.clear.threshold) {
                if ($null -eq $emptySince) { $emptySince = $time }
                if ($null -ne $occupiedSince -and $time - $emptySince -ge 0.12) {
                    $issue = [pscustomobject]@{
                        reason = 'table_cleared_before_trick_complete'
                        trick = $trick + 1
                        seat = $seat
                        time_seconds = [Math]::Round($emptySince, 3)
                        candidates = @($lastCandidates)
                    }
                    break
                }
                continue
            }
            if ($null -eq $occupiedSince) { $occupiedSince = $time }
            $emptySince = $null
        }
        if ($awaitingClear) {
            $distance = [AppCardDistance]::Normalized((Read-Patch $frame $config.clear.box), $clearTemplate, $false)
            if ($distance -gt $config.clear.threshold) {
                $consecutive = 0
                continue
            }
            $consecutive += 1
            if ($consecutive -lt 2) { continue }
            $awaitingClear = $false
            $occupiedSince = $null
            $emptySince = $null
            $consecutive = 0
            continue
        }
        $requiresStrongMatch = $false
        if ($crossSeat) {
            $pose = $seatTransforms[$seat]
            if ($pose.outerEdge) {
                $requiresStrongMatch = -not [AppCardDistance]::HasWhiteBorder(
                    (Read-Patch $frame $pose.outerEdge)
                )
            }
            if (-not [AppCardDistance]::HasWhiteBorder((Read-Patch $frame $pose.edge))) {
                if ($events.Count % 4 -eq 0) {
                    $visible = @(0..3 | Where-Object {
                        $_ -ne $seat -and [AppCardDistance]::HasWhiteBorder(
                            (Read-Patch $frame $seatTransforms[$_].edge)
                        )
                    })
                    if ($visible.Count -ne 1) {
                        $unexpectedOpening = $null
                    } elseif ($null -eq $unexpectedOpening -or $unexpectedOpening.seat -ne $visible[0]) {
                        $unexpectedOpening = @{ seat = $visible[0]; time = $time }
                    } elseif ($time - $unexpectedOpening.time -ge 0.18) {
                        $issue = [pscustomobject]@{
                            reason = 'unexpected_opening_seat'
                            trick = $trick + 1
                            seat = $seat
                            observed_seat = $unexpectedOpening.seat
                            time_seconds = [Math]::Round($unexpectedOpening.time, 3)
                            candidates = @()
                        }
                        break
                    }
                }
                $candidate = $null
                $consecutive = 0
                continue
            }
            $unexpectedOpening = $null
            $observed = Read-Patch $frame $normalizedBox $pose
            $observedCorners = Read-Corners $frame $pose
        }
        $matches = foreach ($sample in $config.templates) {
            if ($sample.card -in $events.card -or (-not $crossSeat -and $sample.seat -ne $seat)) { continue }
            $patch = if ($crossSeat) { $observed } else { Read-Patch $frame $sample.box }
            $distance = [AppCardDistance]::Normalized($patch, $templates[$sample.card], $crossSeat)
            $corner = $null
            if ($crossSeat -and $observedCorners.Count -gt 0 -and $cornerTemplates[$sample.card].Count -gt 0) {
                foreach ($observedCorner in $observedCorners) {
                    foreach ($templateCorner in $cornerTemplates[$sample.card]) {
                        $match = [AppCardDistance]::CompareCorner($observedCorner, $templateCorner)
                        if ($null -eq $corner -or $match.Distance -lt $corner.Distance) {
                            $corner = $match
                        }
                    }
                }
                $distance = 0.6 * $distance + 0.4 * $corner.Distance
            }
            [pscustomobject]@{
                card = $sample.card
                distance = $distance
                rank_distance = if ($corner -and $corner.HasSymbols) { $corner.Rank } else { $null }
                suit_distance = if ($corner -and $corner.HasSymbols) { $corner.Suit } else { $null }
            }
        }
        $ranked = @($matches | Sort-Object distance)
        if ($ranked.Count -eq 0) { break }
        if ($crossSeat) { $lastCandidates = @($ranked | Select-Object -First 3) }
        if ($VerbosePreference -eq 'Continue') {
            $summary = $ranked | Select-Object -First 4 | ForEach-Object {
                '{0} score={1:F3} rank={2:F3} suit={3:F3}' -f $_.card, $_.distance, $_.rank_distance, $_.suit_distance
            }
            Write-Verbose ('{0:F3}s seat {1}: {2}' -f $time, $seat, ($summary -join ' | '))
        }
        $best = $ranked[0]
        $gap = if ($ranked.Count -gt 1) { $ranked[1].distance - $best.distance } else { 1.0 }
        $closeMatch = $crossSeat -and $best.distance -le 0.105 -and $gap -ge 0.006 -and
            ($null -eq $best.rank_distance -or ($best.rank_distance -le 0.85 -and $best.suit_distance -le 0.65))
        $seatThreshold = $threshold
        if ($crossSeat -and $seatTransforms[$seat].outerEdge) {
            $seatThreshold = if ($requiresStrongMatch) { 0.18 } else { 0.22 }
        }
        if ($best.distance -gt $seatThreshold -or ($gap -lt $margin -and -not $closeMatch)) {
            $candidate = $null
            $consecutive = 0
            continue
        }
        $requiredDuration = if ($gap -lt $margin) { 0.24 } else { 0.135 }
        if ($candidate -ne $best.card) {
            $candidate = $best.card
            $consecutive = 0
            $firstSeen = $time
            $firstSeenMs = $frameReceivedMs
        }
        $consecutive += 1
        if ($consecutive -lt 2 -or ($crossSeat -and $time - $firstSeen -lt $requiredDuration)) { continue }

        $handMismatch = $initialCards.Count -and (
            ($seat -eq 1 -and $best.card -notin $remainingHand) -or
            ($seat -ne 1 -and $best.card -in $remainingHand)
        )
        if ($handMismatch) {
            $issue = [pscustomobject]@{
                reason = 'recognized_card_conflicts_with_own_hand'
                trick = $trick + 1
                seat = $seat
                time_seconds = [Math]::Round($time, 3)
                candidates = @($lastCandidates)
            }
            break
        }
        if ($seat -eq 1 -and $initialCards.Count) { [void]$remainingHand.Remove($best.card) }
        $events.Add([pscustomobject]@{
            time_seconds = [Math]::Round($firstSeen, 3)
            trick = $trick + 1
            seat = $seat
            card = $best.card
            distance = [Math]::Round($best.distance, 4)
            confirmed_at_seconds = [Math]::Round($time, 3)
            confirmation_ms = [Math]::Round($scanClock.Elapsed.TotalMilliseconds - $firstSeenMs, 1)
        })
        $lastCandidates = @()
        $seat = ($seat + 1) % 4
        if ($events.Count % 4 -eq 0) {
            $trick += 1
            if ($trick -lt $trickLimit) {
                if ($useTrickEngine) {
                    $lastTrick = @($events | Select-Object -Last 4)
                    $cards = @($lastTrick.card)
                    $contractSuit = if ($calledSuitForTricks) { $calledSuitForTricks } elseif ($trumpSuit) { $trumpSuit } else { '-' }
                    $winner = & $Python -B (Join-Path $PSScriptRoot 'app_video_trick_winner.py') --game-type $gameTypeForTricks $contractSuit $lastTrick[0].seat @cards
                    if ($LASTEXITCODE -ne 0 -or "$winner" -notmatch '^[0-3]$') {
                        throw "Could not determine the winner of trick $trick."
                    }
                    $seat = [int]$winner
                } elseif ($ObserveOpponentBid) {
                    $awaitingObservedLead = $true
                } else {
                    $seat = $config.leads[$trick]
                }
                $awaitingClear = $true
                if ($streamStates) { Write-State 'waiting' 'table_clearing' }
            }
        }
        $candidate = $null
        $consecutive = 0
    }
} finally {
    if ($player) { $player.Close() }
}
if ($crossSeat -and $null -eq $issue -and $trick -lt $trickLimit) {
    $issue = [pscustomobject]@{
        reason = if ($ReadBid -and $null -eq $bid) { 'bid_not_detected' } else { 'scan_ended_before_trick_complete' }
        trick = $trick + 1
        seat = $seat
        time_seconds = [Math]::Round($time, 3)
        candidates = @($lastCandidates)
    }
}
if ($streamStates) {
    if ($issue) { Write-State 'uncertain' $issue.reason }
    elseif ($trick -eq $trickLimit) { Write-State 'complete' }
}
[pscustomobject]@{
    type = 'summary'
    issue = $issue
    bid = $bid
    bid_menu = @($bidMenuEvents.ToArray())
    screen_events = @($screenEvents.ToArray())
    complete_first_trick = $trick -ge 1
    completed_tricks = $trick
    awaiting_seat = if ($trick -lt $trickLimit) { $seat } else { $null }
    awaiting_clear = $awaitingClear
    plays = @($events.ToArray())
} | ConvertTo-Json -Depth 8 -Compress:$streamStates
