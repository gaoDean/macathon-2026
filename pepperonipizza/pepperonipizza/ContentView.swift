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
    @State private var showCroppedSheet = false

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

                HStack {
                    Button(action: {
                        pipelineManager.takePictureAndProcess(latestResult: latestResult)
                        showCroppedSheet = true
                    }) {
                        HStack {
                            if !pipelineManager.isModelLoaded {
                                ProgressView()
                                    .progressViewStyle(CircularProgressViewStyle(tint: .white))
                                    .padding(.trailing, 4)
                            }
                            Text(pipelineManager.isModelLoaded ? "Take Picture" : "Loading Model...")
                        }
                        .font(.headline)
                        .padding()
                        .frame(minWidth: 140)
                        .background(pipelineManager.isModelLoaded ? Color.blue : Color.gray)
                        .foregroundColor(.white)
                        .cornerRadius(10)
                    }
                    .disabled(!pipelineManager.isModelLoaded)

                    Button(action: {
                        pipelineManager.resumeCamera()
                        showCroppedSheet = false
                    }) {
                        Text("Resume")
                            .font(.headline)
                            .padding()
                            .background(Color.green)
                            .foregroundColor(.white)
                            .cornerRadius(10)
                    }
                }
                .padding(.bottom, 30)
            }
        }
        .sheet(isPresented: $showCroppedSheet) {
            CroppedImagesView(
                pipelineManager: pipelineManager,
                onDismiss: {
                    showCroppedSheet = false
                }
            )
        }
    }
}

// MARK: - Cropped Images Review View

struct CroppedImagesView: View {
    @ObservedObject var pipelineManager: PipelineManager
    var onDismiss: () -> Void

    var body: some View {
        NavigationView {
            ScrollView {
                LazyVStack(spacing: 16) {
                    if pipelineManager.isProcessingLLM {
                        VStack(spacing: 12) {
                            ProgressView()
                            Text("Bonsai is correcting text...")
                                .font(.subheadline)
                                .foregroundColor(.secondary)
                        }
                        .padding()
                        .frame(maxWidth: .infinity)
                        .background(Color(.systemGray6))
                        .cornerRadius(12)
                    } else if let result = pipelineManager.formattedOCRResult {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("LLM Correction")
                                .font(.system(size: 14, weight: .bold))
                                .foregroundColor(.blue)
                            
                            Text(result)
                                .font(.system(size: 16, weight: .medium, design: .serif))
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        .padding()
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.blue.opacity(0.1))
                        .cornerRadius(12)
                        .overlay(
                            RoundedRectangle(cornerRadius: 12)
                                .stroke(Color.blue.opacity(0.3), lineWidth: 1)
                        )
                    }

                    Text("\(pipelineManager.croppedImages.count) regions captured")
                        .font(.system(size: 14, weight: .medium))
                        .foregroundColor(.secondary)
                        .padding(.top, 8)

                    ForEach(pipelineManager.croppedImages) { crop in
                        VStack(alignment: .leading, spacing: 8) {
                            // Cropped image
                            Image(uiImage: crop.image)
                                .resizable()
                                .scaledToFit()
                                .frame(maxHeight: 200)
                                .cornerRadius(8)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 8)
                                        .stroke(Color.white.opacity(0.2), lineWidth: 1)
                                )

                            // Label + confidence
                            HStack {
                                Text(crop.label)
                                    .font(.system(size: 14, weight: .bold))
                                Spacer()
                                Text(String(format: "%.1f%%", crop.confidence * 100))
                                    .font(.system(size: 12, weight: .medium))
                                    .foregroundColor(.secondary)
                            }
                            
                            if let text = crop.recognizedText {
                                Text("OCR:")
                                    .font(.system(size: 12, weight: .semibold))
                                    .foregroundColor(.secondary)
                                Text(text)
                                    .font(.system(size: 14, design: .serif))
                                    .foregroundColor(.primary)
                            } else {
                                Text("No text detected")
                                    .font(.system(size: 12, weight: .medium))
                                    .foregroundColor(.secondary)
                            }
                        }
                        .padding()
                        .background(Color(.systemGray6))
                        .cornerRadius(12)
                    }
                }
                .padding()
            }
            .navigationTitle("Captured Regions")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button("Done", action: onDismiss)
                }
            }
        }
    }
}
