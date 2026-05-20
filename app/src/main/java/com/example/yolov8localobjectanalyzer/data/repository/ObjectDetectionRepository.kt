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
import java.nio.ByteOrder
import kotlin.math.min
import androidx.core.graphics.createBitmap
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Tensor

class ObjectDetectionRepository(
    private val modelDataSource: LocalModelDataSource
) {

    init {
        //modelDataSource.loadModel(Constants.MODEL_PATH_26N_32)
        //modelDataSource.loadModel(Constants.MODEL_PATH_26N_INT8)
        //modelDataSource.loadModel(Constants.MODEL_PATH_26N_INTEGER_QUANT)
        modelDataSource.loadModel(Constants.MODEL_PATH_26N_FULL_INTEGER_QUANT)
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
            val inputTensor = modelDataSource.getInputTensor()
            val outputTensor = modelDataSource.getOutputTensor()
            val dataType = inputTensor.dataType()
            // Preprocess image
            val result = prepareInput(bitmap,inputTensor)

            val inputBuffer =result.first

            // Prepare output buffer
            // Output shape: [1, 300, 6]
            when (dataType) {
                DataType.INT8 -> {
                    val outputBuffer = Array(1) {
                        Array(300) {
                            ByteArray(6)
                        }
                    }
                    // Run inference
                    modelDataSource.runInference(inputBuffer, outputBuffer)
                    YOLOPostprocessor.parseOutputShapeInt300x6(
                        outputBuffer,
                        result.second,
                        outputTensor
                    )
                }

                else -> {
                    val outputBuffer = Array(1) {
                        Array(300) {
                            FloatArray(6)
                        }
                    }
                    // Run inference
                    modelDataSource.runInference(inputBuffer, outputBuffer)
                    YOLOPostprocessor.parseOutputShapeFloat300x6(
                        outputBuffer,
                        result.second
                    )
                }
            }


        } catch (e: Exception) {
            e.printStackTrace()
            emptyList()
        } finally {
            bitmap.recycle()
        }
    }


    fun prepareInput(bitmap: Bitmap, inputTensor: Tensor): Pair<ByteBuffer, LetterboxResult> {
        //val resizedBitmap = bitmap.scale(MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
        val result = letterbox(bitmap, MODEL_INPUT_SIZE)

        val scale = inputTensor.quantizationParams().scale
        val zeroPoint = inputTensor.quantizationParams().zeroPoint
        val dataType = inputTensor.dataType()

        val isInt8 = dataType == DataType.INT8

        // Create ByteBuffer for input
        //4 is the float size. 4 * 1 * 640 * 640 * 3 = 4,915,200 bytes
        // integer8: 1 * 640 * 640 * 3 = 1,228,800 bytes
        val byteBuffer = if (isInt8) {
            ByteBuffer.allocateDirect(MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * 3)
        } else {
            ByteBuffer.allocateDirect(4 * MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * 3)
        }

        byteBuffer.order(ByteOrder.nativeOrder())
        val pixels = IntArray(MODEL_INPUT_SIZE * MODEL_INPUT_SIZE)
        result.bitmap.getPixels(
            pixels,
            0,
            MODEL_INPUT_SIZE,
            0,
            0,
            MODEL_INPUT_SIZE,
            MODEL_INPUT_SIZE
        )

        for (pixel in pixels) {
            val r = (pixel shr 16 and 0xFF)
            val g = (pixel shr 8 and 0xFF)
            val b = (pixel and 0xFF)

            if (isInt8) {
                // Quantized path
                // 🔥 Quantize: float → int8
                // Keep raw [0, 255] — NO normalization
                /*byteBuffer.put(r.toByte())
                byteBuffer.put(g.toByte())
                byteBuffer.put(b.toByte())*/

                byteBuffer.put(quantize(r, scale, zeroPoint))
                byteBuffer.put(quantize(g, scale, zeroPoint))
                byteBuffer.put(quantize(b, scale, zeroPoint))

            } else {
                // Float path
                // YOLOv8 expects RGB format, normalized to [0,1]
                byteBuffer.putFloat(r / 255f)
                byteBuffer.putFloat(g / 255f)
                byteBuffer.putFloat(b / 255f)
            }
        }

        //resizedBitmap.recycle()
        return Pair(byteBuffer, result)
    }

    fun quantize(value: Int, scale: Float, zeroPoint: Int): Byte {
        val normalized = value / 255f  // depends on model!
        val q = (normalized / scale + zeroPoint).toInt()
        return q.coerceIn(-128, 127).toByte()
    }

    //converts it into a square image of a fixed size (default 640×640) while preserving the original aspect ratio.
    // It does this using a technique called letterboxing.
    /*Resize it so it fits inside a size × size square
    Preserve aspect ratio (no stretching)
    Fill unused space with black padding
    Return:
        the padded output image
        the scale factor used
        the X/Y padding offsets
    */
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