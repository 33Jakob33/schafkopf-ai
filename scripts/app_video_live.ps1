function Initialize-AppCapture {
    Add-Type -AssemblyName System.Drawing
    Add-Type -ReferencedAssemblies System.Drawing -TypeDefinition @"
using System;
using System.Drawing;
using System.Runtime.InteropServices;
public static class AppWindowCapture
{
    [StructLayout(LayoutKind.Sequential)]
    private struct Rect { public int Left, Top, Right, Bottom; }
    [DllImport("user32.dll")] private static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] private static extern bool IsIconic(IntPtr window);
    [DllImport("dwmapi.dll")] private static extern int DwmGetWindowAttribute(IntPtr window, int attribute, out Rect rect, int bytes);
    [DllImport("gdi32.dll")] public static extern bool DeleteObject(IntPtr handle);
    public static Bitmap Capture(long id, int expectedWidth, int expectedHeight)
    {
        IntPtr window = new IntPtr(id);
        if (window == IntPtr.Zero || GetForegroundWindow() != window || IsIconic(window))
            throw new InvalidOperationException("The game window is not in the foreground.");
        Rect bounds;
        if (DwmGetWindowAttribute(window, 9, out bounds, Marshal.SizeOf(typeof(Rect))) != 0)
            throw new InvalidOperationException("The game window bounds are unavailable.");
        int width = bounds.Right - bounds.Left, height = bounds.Bottom - bounds.Top;
        if (width < 640 || height < 360 || Math.Abs((double)width / height * expectedHeight / expectedWidth - 1.0) > 0.025)
            throw new InvalidOperationException("The game window size does not match the calibrated aspect ratio.");
        Bitmap screen = new Bitmap(width, height);
        try
        {
            using (Graphics graphics = Graphics.FromImage(screen))
                graphics.CopyFromScreen(bounds.Left, bounds.Top, 0, 0, screen.Size);
            return screen;
        }
        catch { screen.Dispose(); throw; }
    }
}
"@
}

function Read-LiveFrame {
    $bitmap = [AppWindowCapture]::Capture($WindowHandle, $config.width, $config.height)
    try {
        $handle = $bitmap.GetHbitmap()
        try {
            $frame = [Windows.Interop.Imaging]::CreateBitmapSourceFromHBitmap(
                $handle, [IntPtr]::Zero, [Windows.Int32Rect]::Empty,
                [Windows.Media.Imaging.BitmapSizeOptions]::FromWidthAndHeight($config.width, $config.height)
            )
            $frame.Freeze()
            return $frame
        } finally {
            [void][AppWindowCapture]::DeleteObject($handle)
        }
    } finally {
        $bitmap.Dispose()
    }
}

function Write-State([string]$Status, [string]$Reason = '') {
    if (-not $streamStates) { return }
    $current = @($events | Where-Object trick -eq ($trick + 1))
    $completed = @(for ($number = 1; $number -le $trick; $number++) {
        [pscustomobject]@{ number = $number; plays = @($events | Where-Object trick -eq $number) }
    })
    $activeGame = $null
    if ($useTrickEngine -and (-not $ReadBid -or $bid)) { $activeGame = $gameTypeForTricks }
    [pscustomobject]@{
        type = 'state'
        status = $Status
        reason = $Reason
        source = $sourceName
        emitted_at_utc = [DateTime]::UtcNow.ToString('o')
        source_seconds = [Math]::Round($time, 3)
        processing_ms = [Math]::Round($scanClock.Elapsed.TotalMilliseconds - $frameReceivedMs, 1)
        next_seat = if ($trick -lt $trickLimit) { $seat } else { $null }
        own_seat = 1
        confirmed_plays = $events.Count
        last_confirmation_ms = if ($events.Count -gt 0) { $events[$events.Count - 1].confirmation_ms } else { $null }
        own_hand = @($remainingHand.ToArray())
        hand_source = $handSource
        contract = [pscustomobject]@{
            game_type = $activeGame
            called_suit = $calledSuitForTricks
            trump_suit = $trumpSuit
            declarer = $knownDeclarer
        }
        current_trick = $current
        completed_tricks = $completed
    } | ConvertTo-Json -Depth 8 -Compress
}
