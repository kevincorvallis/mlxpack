// Compiled on demand by hardware.py with the system Swift compiler.
import Foundation
import Metal

struct ProbeError: Error { let message: String }
func require<T>(_ value: T?, _ message: String) throws -> T {
    guard let value = value else { throw ProbeError(message: message) }
    return value
}

func run() throws {
    let mib = try require(Int(CommandLine.arguments[1]), "invalid size")
    let duration = try require(Double(CommandLine.arguments[2]), "invalid duration")
    let bytes = mib * 1024 * 1024
    let device = try require(MTLCreateSystemDefaultDevice(), "Metal unavailable")
    let queue = try require(device.makeCommandQueue(), "queue unavailable")
    let source = try require(device.makeBuffer(length: bytes, options: .storageModeShared), "allocation failed")
    let dest = try require(device.makeBuffer(length: bytes, options: .storageModeShared), "allocation failed")
    arc4random_buf(source.contents(), bytes)
    memset(dest.contents(), 0, bytes)

    func copy() throws {
        let cmd = try require(queue.makeCommandBuffer(), "no command buffer")
        let blit = try require(cmd.makeBlitCommandEncoder(), "no blit encoder")
        blit.copy(from: source, sourceOffset: 0, to: dest, destinationOffset: 0, size: bytes)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        if cmd.status != .completed { throw ProbeError(message: cmd.error?.localizedDescription ?? "copy failed") }
    }

    try copy()
    var count = 0
    let start = ProcessInfo.processInfo.systemUptime
    repeat {
        try autoreleasepool { try copy() }
        count += 1
    } while ProcessInfo.processInfo.systemUptime - start < duration
    let elapsed = ProcessInfo.processInfo.systemUptime - start
    guard memcmp(source.contents(), dest.contents(), bytes) == 0 else {
        throw ProbeError(message: "Metal copy failed validation")
    }
    let rate = Double(bytes) * Double(count) / elapsed / 1e9
    let result: [String: Any] = [
        "method": "Metal blit between shared buffers with command completion per copy",
        "device": device.name, "unified_memory": device.hasUnifiedMemory, "buffer_bytes": bytes,
        "runs": ["device_to_device": ["payload_GBps": rate, "logical_read_plus_write_GBps": 2 * rate,
                                     "seconds": elapsed, "copies": count]]
    ]
    print(String(decoding: try JSONSerialization.data(withJSONObject: result), as: UTF8.self))
}

do {
    try run()
} catch {
    FileHandle.standardError.write(Data("\(error)\n".utf8))
    exit(1)
}
