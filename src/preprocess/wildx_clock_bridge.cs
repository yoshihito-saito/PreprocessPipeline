// Run only inside the private evidence copy prepared by wildx_clock.py.
using System;
using System.IO;
using System.Collections.Generic;
using System.Web.Script.Serialization;
using USB512_interface;

internal static class Replay {
    static int Main() {
        string dir = AppDomain.CurrentDomain.BaseDirectory;
        var json = new JavaScriptSerializer();
        var info = json.Deserialize<Dictionary<string,object>>(
            File.ReadAllText(Path.Combine(dir, "fine_source_clock_status.json")));
        var source = NpFineClockWire.ReadCompanion(
            File.ReadAllBytes(Path.Combine(dir, "first_source_clock_sector6.bin")),
            File.ReadAllBytes(Path.Combine(dir, "recorded_clock.bin")),
            Convert.ToInt32(info["logger_version"]), Convert.ToUInt32(info["session_id"]),
            Convert.ToUInt32(info["ap_hz"]), Convert.ToString(info["recorded_uid"]),
            Convert.ToUInt64(Convert.ToString(info["recorded_token_hex"]), 16));
        string error;
        var result = NpFineClockRecording.MapSd(dir, source, out error);
        if (result != null) return 0;
        Console.Error.WriteLine(error);
        return 1;
    }
}
