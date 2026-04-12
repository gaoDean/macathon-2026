//
//  CameraManager.swift
//  pepperonipizza
//
//  Lightweight AVFoundation camera for photo capture.
//  Does NOT depend on YOLO — standalone implementation.
//

import AVFoundation
import UIKit

@MainActor
class CameraManager: NSObject, ObservableObject {
    let session = AVCaptureSession()
    private let photoOutput = AVCapturePhotoOutput()
    private let videoOutput = AVCaptureVideoDataOutput()
    private let videoQueue = DispatchQueue(label: "camera.video.queue", qos: .userInitiated)
    private var photoContinuation: CheckedContinuation<UIImage?, Never>?

    /// Called for each live camera frame.
    var onFrame: ((CVPixelBuffer) -> Void)?

    @Published var isSessionRunning = false

    override init() {
        super.init()
        setupSession()
    }

    private func setupSession() {
        session.beginConfiguration()
        session.sessionPreset = .photo

        // Camera input
        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: camera) else {
            print("❌ [Camera] Failed to get camera device")
            session.commitConfiguration()
            return
        }

        if session.canAddInput(input) {
            session.addInput(input)
        }

        // Photo output
        if session.canAddOutput(photoOutput) {
            session.addOutput(photoOutput)
        }

        // Video output (for realtime YOLO processing)
        videoOutput.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)
        ]
        videoOutput.alwaysDiscardsLateVideoFrames = true
        videoOutput.setSampleBufferDelegate(self, queue: videoQueue)

        if session.canAddOutput(videoOutput) {
            session.addOutput(videoOutput)
        }

        if let connection = videoOutput.connection(with: .video), connection.isVideoOrientationSupported {
            connection.videoOrientation = .portrait
        }

        session.commitConfiguration()
    }

    func startSession() {
        guard !session.isRunning else { return }
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            self?.session.startRunning()
            DispatchQueue.main.async {
                self?.isSessionRunning = true
            }
        }
    }

    func stopSession() {
        guard session.isRunning else { return }
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            self?.session.stopRunning()
            DispatchQueue.main.async {
                self?.isSessionRunning = false
            }
        }
    }

    /// Capture a photo, compress to 680x680, and return as UIImage.
    func capturePhoto() async -> UIImage? {
        return await withCheckedContinuation { continuation in
            self.photoContinuation = continuation
            let settings = AVCapturePhotoSettings()
            settings.flashMode = .off
            self.photoOutput.capturePhoto(with: settings, delegate: self)
        }
    }

    /// Compress a UIImage to 680x680 for VLM processing.
    /// Uses JPEG compression to minimize memory footprint.
    static func compressForVLM(_ image: UIImage) -> UIImage? {
        let targetSize = CGSize(width: 680, height: 680)
        let renderer = UIGraphicsImageRenderer(size: targetSize)
        let resized = renderer.image { _ in
            image.draw(in: CGRect(origin: .zero, size: targetSize))
        }

        // Re-encode as JPEG to reduce memory footprint
        guard let jpegData = resized.jpegData(compressionQuality: 0.85),
              let compressed = UIImage(data: jpegData) else {
            return resized
        }
        return compressed
    }
}

// MARK: - AVCapturePhotoCaptureDelegate

extension CameraManager: AVCapturePhotoCaptureDelegate, AVCaptureVideoDataOutputSampleBufferDelegate {
    nonisolated func photoOutput(
        _ output: AVCapturePhotoOutput,
        didFinishProcessingPhoto photo: AVCapturePhoto,
        error: Error?
    ) {
        Task { @MainActor in
            defer { photoContinuation = nil }

            if let error = error {
                print("❌ [Camera] Photo capture error: \(error.localizedDescription)")
                photoContinuation?.resume(returning: nil)
                return
            }

            guard let data = photo.fileDataRepresentation(),
                  let fullImage = UIImage(data: data) else {
                print("❌ [Camera] Failed to get image data from photo")
                photoContinuation?.resume(returning: nil)
                return
            }

            // Compress to 680x680 immediately to avoid holding full-res image in memory
            let compressed = CameraManager.compressForVLM(fullImage)
            photoContinuation?.resume(returning: compressed)
        }
    }

    nonisolated func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard output === videoOutput,
              let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

        Task { @MainActor in
            self.onFrame?(pixelBuffer)
        }
    }
}
