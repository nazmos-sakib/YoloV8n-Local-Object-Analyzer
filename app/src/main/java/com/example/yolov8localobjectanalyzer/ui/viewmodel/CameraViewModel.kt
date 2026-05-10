package com.example.yolov8localobjectanalyzer.ui.viewmodel

// presentation/viewmodel/CameraViewModel.kt

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.util.Log
import androidx.camera.core.ImageProxy
import androidx.camera.view.PreviewView
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.example.yolov8localobjectanalyzer.data.repository.ObjectDetectionRepository
import com.example.yolov8localobjectanalyzer.domain.model.DetectedObject
import com.example.yolov8localobjectanalyzer.utils.Constants.ImageDebugTag
import com.example.yolov8localobjectanalyzer.utils.Constants.PerformanceDebugTag
import com.example.yolov8localobjectanalyzer.utils.Constants.UiDebugTag
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream


class CameraViewModel(
    private val repository: ObjectDetectionRepository
) : ViewModel() {

    private val _detectedObjects = MutableStateFlow<List<DetectedObject>>(emptyList())
    val detectedObjects: StateFlow<List<DetectedObject>> = _detectedObjects.asStateFlow()

    private val _isProcessing = MutableStateFlow(false)
    val isProcessing: StateFlow<Boolean> = _isProcessing.asStateFlow()

    private val _imageProxyFps = MutableStateFlow(0f)
    val imageProxyFps: StateFlow<Float> = _imageProxyFps.asStateFlow()
    private val _displayFps = MutableStateFlow(0f)
    val displayFps: StateFlow<Float> = _displayFps.asStateFlow()

    private val _inferenceFps = MutableStateFlow(0f)
    val inferenceFps: StateFlow<Float> = _inferenceFps.asStateFlow()

    private var frameCount = 0
    private var lastTime = System.currentTimeMillis()

    init {
        //initializeModel()
        repository.initialize()
    }

    private var imageProxyFrameCount = 0L
    private var imageProxyLastTimestamp = 0L
    fun  updateImageProxyFPS(){
        val now = System.currentTimeMillis()
        imageProxyFrameCount++
        if (imageProxyLastTimestamp == 0L) {
            imageProxyLastTimestamp = now
            return
        }

        val diff = now - imageProxyLastTimestamp
        if (diff >= 1000) {
            _imageProxyFps.value = imageProxyFrameCount * 1000f / diff
            //Log.d(PerformanceDebugTag, "Camera FPS: ${_cameraFps.value}")
            imageProxyFrameCount = 0
            imageProxyLastTimestamp = now
        }
    }

    fun processFrame(bitmap: Bitmap) {
        if (_isProcessing.value) return


        viewModelScope.launch(Dispatchers.IO) {
            val now = System.currentTimeMillis()
            _isProcessing.value = true

            try {
                val results = repository.detectObjects(bitmap)
                Log.d(UiDebugTag, "viewmodel: processFrame: objects found: ${results.size}")
                Log.d(UiDebugTag, "viewmodel: processFrame: $results")
                withContext(Dispatchers.Main) {
                    _detectedObjects.value = results
                    updateCameraFPS()
                }
            } catch (e: Exception) {
                e.printStackTrace()
            } finally {
                _isProcessing.value = false
            }

            Log.d(PerformanceDebugTag, "viewModel: processFrame: time to inference:        ${System.currentTimeMillis()-now}")
        }
    }




    var timeForSaveImage = System.currentTimeMillis()
    // /storage/emulated/0/Android/data/com.example.cameraobjectanalyzer/files/debug_xxx.jpg
    fun saveImageProxy(context: Context, jpegBytes:  ByteArray, rotationDegree: Float) {


        if (System.currentTimeMillis() - timeForSaveImage < 1000) return

        try {
            val bitmap = BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.size)

            //metadata about how to transform geometry. stores a mathematical transformation description
            val matrix = Matrix()
            //“When you draw this image, rotate every pixel by X degrees around a pivot.”
            matrix.postRotate(rotationDegree)

            val rotatedBitmap = Bitmap.createBitmap(
                bitmap, 0, 0,
                bitmap.width, bitmap.height,
                matrix, true
            )

            saveImageProxy(context,rotatedBitmap)

        } finally {

        }
    }



     fun saveImageProxy(context: Context, bitmap: Bitmap ) {

         if (System.currentTimeMillis() - timeForSaveImage < 1000) return

        try {
            val file = File(
                context.getExternalFilesDir(null),
                "debug_${System.currentTimeMillis()}.jpg"
            )

            FileOutputStream(file).use { out ->
                bitmap.compress(Bitmap.CompressFormat.JPEG, 100, out)
            }

            Log.d("DEBUG_IMAGE", "Saved: ${file.absolutePath}")

        } finally {

        }
    }




    fun viewModelFPSRateLimit(){
        if (_isProcessing.value) return

        _isProcessing.value = true
        Log.d(PerformanceDebugTag, "viewModelFPSRateLimit")
        updateCameraFPS()

        viewModelScope.launch {
            delay(1000) // performance delay
            _isProcessing.value = false
        }
    }

    fun debugInfo(imgProxy:ImageProxy,previewView: PreviewView){
        if (_isProcessing.value) return


        Log.d(ImageDebugTag, "viewModel:debugInfo: imageProxy-> rotation:${imgProxy.imageInfo.rotationDegrees}")
        Log.d(ImageDebugTag, "viewModel:debugInfo: imageProxy-> width:${imgProxy.width} height: ${imgProxy.height}")
        Log.d(ImageDebugTag, "viewModel:debugInfo: imageProxy-> format:${imgProxy.format}")

        Log.d(ImageDebugTag, "viewModel:debugInfo: previewView-> width:${previewView.width} height: ${previewView.height}")
        Log.d(ImageDebugTag, "viewModel:debugInfo: previewView-> rotation:${previewView.display.rotation}")
        //Log.d(ImageDebugTag, "Canvas: Canvas: width:${size.width} height: ${size.height}")

    }



    private var cameraFrameCount = 0
    private var lastCameraTimestamp = 0L
    fun updateCameraFPS() {
        val now = System.currentTimeMillis()
        cameraFrameCount++
        if (lastCameraTimestamp == 0L) {
            lastCameraTimestamp = now
            return
        }
        val diff = now - lastCameraTimestamp
        if (diff >= 1000) {
            _inferenceFps.value = cameraFrameCount * 1000f / diff
            //Log.d(PerformanceDebugTag, "Camera FPS: ${_cameraFps.value}")
            frameCount = 0
            lastTime = now
        }
    }

    override fun onCleared() {
        super.onCleared()
    }

    fun updateDisplayFps(frameCount: Int) {
        _displayFps.value = frameCount.toFloat()
    }
}