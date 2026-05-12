package com.example.yolov8localobjectanalyzer.data.repository

// data/repository/ObjectDetectionRepository.kt

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import com.example.yolov8localobjectanalyzer.data.datasource.LocalModelDataSource
import com.example.yolov8localobjectanalyzer.domain.model.DetectedObject
import com.example.yolov8localobjectanalyzer.utils.Constants
import com.example.yolov8localobjectanalyzer.utils.Constants.MODEL_INPUT_SIZE
import java.nio.ByteBuffer
import androidx.core.graphics.scale
import com.example.yolov8localobjectanalyzer.domain.model.LetterboxResult
import com.example.yolov8localobjectanalyzer.utils.YOLOPostprocessor
import org.tensorflow.lite.Interpreter
import java.nio.ByteOrder
import kotlin.math.min
import kotlin.times
import androidx.core.graphics.createBitmap

class ObjectDetectionRepository(
    private val modelDataSource: LocalModelDataSource
) {

    init {
        modelDataSource.loadModel(Constants.MODEL_PATH_26N_32)
    }

    /**
     * Initialize model
     */
    fun initialize() {
         //modelDataSource.loadModel(Constants.MODEL_PATH)
    }

    /**
     * Detect objects in bitmap
     */
    suspend fun detectObjects(bitmap: Bitmap): List<DetectedObject> {
        return try {
            // Preprocess image
            val result = prepareInput(bitmap)

            val inputBuffer =result.first

            // Prepare output buffer
            // Output shape: [1, 300, 6]
            val outputBuffer = Array(1) {
                Array(300) {
                    FloatArray(6)
                }
            }

            // Run inference
            modelDataSource.runInference(inputBuffer, outputBuffer)

            //return statement
            // Postprocess results
            YOLOPostprocessor.parseOutputShape300x6(
                outputBuffer,
                result.second
            )
        } catch (e: Exception) {
            e.printStackTrace()
            emptyList()
        } finally {
            bitmap.recycle()
        }
    }


    fun prepareInput(bitmap: Bitmap): Pair<ByteBuffer, LetterboxResult> {
        //val resizedBitmap = bitmap.scale(MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
        val result = letterbox(bitmap, MODEL_INPUT_SIZE)
        // Create ByteBuffer for input
        val byteBuffer = ByteBuffer.allocateDirect(
            4 * MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * 3
        )
        byteBuffer.order(ByteOrder.nativeOrder())

        // Convert bitmap to normalized float values (0-1 range)
        val pixels = IntArray(Constants.MODEL_INPUT_SIZE * Constants.MODEL_INPUT_SIZE)
        result.bitmap.getPixels(pixels, 0, Constants.MODEL_INPUT_SIZE, 0, 0,
            Constants.MODEL_INPUT_SIZE, Constants.MODEL_INPUT_SIZE)

        for (pixel in pixels) {
            val r = ((pixel shr 16 and 0xFF) / 255.0f)
            val g = ((pixel shr 8 and 0xFF) / 255.0f)
            val b = ((pixel and 0xFF) / 255.0f)

            // YOLOv8 expects RGB format, normalized to [0,1]
            byteBuffer.putFloat(r)
            byteBuffer.putFloat(g)
            byteBuffer.putFloat(b)
        }

        //resizedBitmap.recycle()
        return Pair(byteBuffer, result)
    }

    fun letterbox(bitmap: Bitmap, size: Int = 640): LetterboxResult {
        val width = bitmap.width
        val height = bitmap.height

        val scale = min(size / width.toFloat(), size / height.toFloat())

        val newWidth = (width * scale).toInt()
        val newHeight = (height * scale).toInt()

        val resized = bitmap.scale(newWidth, newHeight)

        val output = createBitmap(size, size)
        val canvas = Canvas(output)

        val padX = (size - newWidth) / 2f
        val padY = (size - newHeight) / 2f

        canvas.drawColor(Color.BLACK)
        canvas.drawBitmap(resized, padX, padY, null)

        return LetterboxResult(output, scale, padX, padY)
    }

    /**
     * Clean up resources
     */
    fun close() {
        modelDataSource.close()
    }
}