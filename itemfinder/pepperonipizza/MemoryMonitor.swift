import Foundation
import MachO

class MemoryMonitor: ObservableObject {
    @Published var currentMemory: Double = 0
    @Published var peakMemory: Double = 0
    
    private var timer: Timer?
    
    init() {
        start()
    }
    
    func start() {
        timer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            self?.updateMemoryStats()
        }
    }
    
    func stop() {
        timer?.invalidate()
    }
    
    private func updateMemoryStats() {
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size) / 4
        
        let kerr: kern_return_t = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
            }
        }
        
        if kerr == KERN_SUCCESS {
            let usedMB = Double(info.resident_size) / 1024.0 / 1024.0
            DispatchQueue.main.async {
                self.currentMemory = usedMB
                if usedMB > self.peakMemory {
                    self.peakMemory = usedMB
                }
            }
        }
    }
}
