//
//  ContentView.swift
//  pepperonipizza
//
//  Real-time segmentation MVP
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

                Text("What do you want to find?")
                    .font(.system(size: 28, weight: .bold))
                    .foregroundColor(.white)

                TextField("e.g. person, car, dog...", text: $searchText)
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

    @State private var latestResult: YOLOResult?

    var body: some View {
        ZStack {
            YOLOCamera(
                searchText: searchText,
                controller: pipelineManager.cameraController,
                onResult: { result in
                    if !pipelineManager.isPaused {
                        self.latestResult = result
                    }
                }
            )
            .ignoresSafeArea()

            VStack {
                HStack {
                    Button(action: onBack) {
                        HStack(spacing: 6) {
                            Image(systemName: "chevron.left")
                            Text("Back")
                        }
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundColor(.white)
                        .padding(.horizontal, 16)
                        .padding(.vertical, 8)
                        .background(Color.black.opacity(0.5))
                        .cornerRadius(20)
                    }
                    Spacer()
                }
                .padding(.horizontal, 16)
                .padding(.top, 8)

                Spacer()
            }
        }
    }
}
