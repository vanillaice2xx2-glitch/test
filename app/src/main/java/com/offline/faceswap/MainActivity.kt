package com.offline.faceswap

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.viewModels
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import com.offline.faceswap.ui.FaceSwapViewModel
import com.offline.faceswap.ui.MainScreen

class MainActivity : ComponentActivity() {

    private val viewModel: FaceSwapViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                MainScreen(viewModel = viewModel)
            }
        }
    }
}
