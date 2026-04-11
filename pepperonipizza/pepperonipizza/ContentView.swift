//
//  ContentView.swift
//  pepperonipizza
//
//  Real-time Target Finder with Proximity Feedback
//

import SwiftUI
import YOLO
import Vision

struct ContentView: View {
    @State private var searchText = ""
    @State private var isDetecting = false
    @StateObject private var pipelineManager = PipelineManager()
    @StateObject private var memoryMonitor = MemoryMonitor()
    
    var body: some View {
        Group {
            if isDetecting {
                DetectionView(searchText: searchText, pipelineManager: pipelineManager, onBack: {
                    isDetecting = false
                })
            } else {
                PromptView(searchText: $searchText, onGo: {
                    isDetecting = true
                })
            }
        }
        .overlay(alignment: .topTrailing) {
            MemoryMonitorView(monitor: memoryMonitor)
                .padding(.top, 50)
                .padding(.trailing, 16)
        }
    }
}

struct MemoryMonitorView: View {
    @ObservedObject var monitor: MemoryMonitor
    
    var body: some View {
        VStack(alignment: .trailing, spacing: 4) {
            Text("RAM: \(Int(monitor.currentMemory))MB")
            Text("MAX: \(Int(monitor.peakMemory))MB")
        }
        .font(.system(size: 10, weight: .bold, design: .monospaced))
        .foregroundColor(.green)
        .padding(6)
        .background(Color.black.opacity(0.6))
        .cornerRadius(6)
    }
}

// MARK: - Prompt Screen

struct PromptView: View {
    @Binding var searchText: String
    var onGo: () -> Void

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            VStack(spacing: 32) {
                Spacer()

                Text("🔍")
                    .font(.system(size: 64))

                Text("Target Finder")
                    .font(.system(size: 28, weight: .bold))
                    .foregroundColor(.white)

                TextField("What do you want to find?", text: $searchText)
                    .textFieldStyle(.plain)
                    .submitLabel(.go)
                    .onSubmit {
                        if !searchText.trimmingCharacters(in: .whitespaces).isEmpty {
                            onGo()
                        }
                    }
                    .font(.system(size: 20))
                    .padding()
                    .background(Color.white.opacity(0.15))
                    .cornerRadius(12)
                    .foregroundColor(.white)
                    .autocorrectionDisabled()
                    .textInputAutocapitalization(.never)
                    .padding(.horizontal, 32)

                Button(action: onGo) {
                    Text("Start Scanning")
                        .font(.system(size: 18, weight: .semibold))
                        .foregroundColor(.black)
                        .padding(.horizontal, 48)
                        .padding(.vertical, 14)
                        .background(Color.white)
                        .cornerRadius(12)
                }
                .disabled(searchText.trimmingCharacters(in: .whitespaces).isEmpty)
                .opacity(searchText.trimmingCharacters(in: .whitespaces).isEmpty ? 0.4 : 1.0)

                Spacer()
                Spacer()
            }
        }
    }
}

// MARK: - Detection Screen

struct DetectionView: View {
    let searchText: String
    @ObservedObject var pipelineManager: PipelineManager
    var onBack: () -> Void

    var body: some View {
        ZStack {
            YOLOCamera(
                searchText: searchText,
                controller: pipelineManager.cameraController,
                onResult: { result in
                    pipelineManager.updateTarget(with: result)
                }
            )
            .ignoresSafeArea()

            // HUD Overlays
            VStack {
                HStack {
                    Button(action: {
                        pipelineManager.stopScanning()
                        onBack()
                    }) {
                        HStack(spacing: 6) {
                            Image(systemName: "chevron.left")
                            Text("Stop")
                        }
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundColor(.white)
                        .padding(.horizontal, 16)
                        .padding(.vertical, 8)
                        .background(Color.black.opacity(0.5))
                        .cornerRadius(20)
                    }
                    Spacer()
                    
                    Text(searchText.uppercased())
                        .font(.system(size: 14, weight: .black, design: .monospaced))
                        .foregroundColor(.white)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(Color.blue)
                        .cornerRadius(6)
                }
                .padding(.horizontal, 16)
                .padding(.top, 8)

                Spacer()
                
                // Centering HUD (Crosshair)
                ZStack {
                    Circle()
                        .stroke(Color.white.opacity(0.3), lineWidth: 1)
                        .frame(width: 40, height: 40)
                    
                    Rectangle()
                        .fill(Color.white.opacity(0.5))
                        .frame(width: 1, height: 20)
                    
                    Rectangle()
                        .fill(Color.white.opacity(0.5))
                        .frame(width: 20, height: 1)
                }
                
                Spacer()
                
                // Proximity Indicator
                if let detection = pipelineManager.filteredDetection {
                    VStack(spacing: 8) {
                        Text("TARGET FOUND")
                            .font(.system(size: 12, weight: .bold))
                            .foregroundColor(.green)
                            .shadow(radius: 2)
                        
                        ProgressView(value: detection.confidence)
                            .progressViewStyle(LinearProgressViewStyle(tint: .green))
                            .frame(width: 120)
                            .background(Color.black.opacity(0.3))
                            .cornerRadius(2)
                    }
                    .padding(.bottom, 60)
                }
            }
        }
        .onAppear {
            pipelineManager.startScanning(for: searchText)
        }
    }
}
