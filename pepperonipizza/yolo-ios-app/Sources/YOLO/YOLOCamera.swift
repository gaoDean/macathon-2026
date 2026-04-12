// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//  This file is part of the Ultralytics YOLO Package, providing real-time camera-based object detection.
//  Licensed under AGPL-3.0. For commercial use, refer to Ultralytics licensing: https://ultralytics.com/license
//  Access the source code: https://github.com/ultralytics/yolo-ios-app
//
//  The YOLOCamera component provides a SwiftUI view for real-time object detection using device cameras.
//  It wraps the underlying YOLOView component to provide a clean SwiftUI interface for camera feed processing,
//  model inference, and result display. The component automatically handles camera setup, frame capture,
//  model loading, and inference processing, making it simple to add real-time object detection capabilities
//  to SwiftUI applications with minimal code. Results are exposed through a callback for custom handling
//  of detection results.

import AVFoundation
import SwiftUI

/// Controller object that exposes pause/resume/capturePhoto from the underlying YOLOView to SwiftUI.
@MainActor
public class YOLOCameraController: ObservableObject {
  /// The underlying YOLOView, set automatically when the representable is created.
  internal weak var yoloView: YOLOView?

  public init() {}

  /// Pause the camera feed and inference.
  public func pause() {
    yoloView?.stop()
  }

  /// Resume the camera feed and inference.
  public func resume() {
    yoloView?.resume()
  }

  /// Capture a high-resolution photo from the camera.
  public func capturePhoto(includingOverlays: Bool = true, completion: @escaping (UIImage?) -> Void) {
    yoloView?.capturePhoto(includingOverlays: includingOverlays, completion: completion)
  }

  /// Pause only the inference processing while keeping the camera active.
  public func pauseInference() {
    yoloView?.setInferenceFlag(ok: false)
  }

  /// Resume the inference processing.
  public func resumeInference() {
    yoloView?.setInferenceFlag(ok: true)
  }
}

/// A SwiftUI view that provides real-time camera-based object detection using YOLO models.
public struct YOLOCamera: View {
  public let modelPathOrName: String?
  public let modelURL: URL?
  public let task: YOLOTask
  public let cameraPosition: AVCaptureDevice.Position
  public let onDetection: ((YOLOResult) -> Void)?
  public var controller: YOLOCameraController?
  public let searchText: String?

  public init(
    modelPathOrName: String,
    task: YOLOTask = .detect,
    cameraPosition: AVCaptureDevice.Position = .back,
    controller: YOLOCameraController? = nil,
    onDetection: ((YOLOResult) -> Void)? = nil
  ) {
    self.modelPathOrName = modelPathOrName
    self.modelURL = nil
    self.task = task
    self.cameraPosition = cameraPosition
    self.controller = controller
    self.onDetection = onDetection
    self.searchText = nil
  }

  public init(
    searchText: String,
    modelPathOrName: String = "yoloe-26m-seg",
    task: YOLOTask = .segment,
    cameraPosition: AVCaptureDevice.Position = .back,
    controller: YOLOCameraController? = nil,
    onResult: ((YOLOResult) -> Void)? = nil
  ) {
    self.searchText = searchText
    self.modelPathOrName = modelPathOrName
    self.modelURL = nil
    self.task = task
    self.cameraPosition = cameraPosition
    self.controller = controller
    self.onDetection = onResult
  }

  public init(
    url: URL,
    task: YOLOTask = .detect,
    cameraPosition: AVCaptureDevice.Position = .back,
    controller: YOLOCameraController? = nil,
    onDetection: ((YOLOResult) -> Void)? = nil
  ) {
    self.modelPathOrName = nil
    self.modelURL = url
    self.task = task
    self.cameraPosition = cameraPosition
    self.controller = controller
    self.onDetection = onDetection
    self.searchText = nil
  }

  public var body: some View {
    YOLOViewRepresentable(
      modelPathOrName: modelPathOrName,
      modelURL: modelURL,
      task: task,
      cameraPosition: cameraPosition,
      controller: controller,
      searchText: searchText
    ) { result in
      self.onDetection?(result)
    }
  }
}

struct YOLOViewRepresentable: UIViewRepresentable {
  let modelPathOrName: String?
  let modelURL: URL?
  let task: YOLOTask
  let cameraPosition: AVCaptureDevice.Position
  let controller: YOLOCameraController?
  let searchText: String?
  let onDetection: ((YOLOResult) -> Void)?

  func makeUIView(context: Context) -> YOLOView {
    let modelPath = modelURL?.path ?? modelPathOrName ?? ""
    assert(!modelPath.isEmpty, "Either modelPathOrName or modelURL must be provided")
    let view = YOLOView(frame: .zero, modelPathOrName: modelPath, task: task)
    if cameraPosition == .front {
      view.pendingCameraPosition = .front
    }
    // Wire up the controller so SwiftUI can call pause/resume/capturePhoto
    controller?.yoloView = view
    view.searchText = searchText
    return view
  }

  func updateUIView(_ uiView: YOLOView, context: Context) {
    uiView.onDetection = onDetection
    // Keep controller reference up to date
    controller?.yoloView = uiView
    uiView.searchText = searchText
  }

  static func dismantleUIView(_ uiView: YOLOView, coordinator: ()) {
    uiView.stop()
    uiView.clearModel()
  }
}
