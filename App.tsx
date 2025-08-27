import React, {useEffect, useRef, useState} from 'react';
import {
  SafeAreaView,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import {
  Camera,
  useCameraDevice,
  useCameraPermission,
} from 'react-native-vision-camera';
import {Tflite} from 'react-native-fast-tflite';
import RNFS from 'react-native-fs';

// Define the structure for a single prediction result
interface Prediction {
  confidence: number;
  index: number;
  label: string;
}

function App(): React.JSX.Element {
  // Camera state and permissions
  const {hasPermission, requestPermission} = useCameraPermission();
  const device = useCameraDevice('back');
  const camera = useRef<Camera>(null);

  // AI model state
  const [tflite, setTflite] = useState<Tflite | null>(null);
  const [labels, setLabels] = useState<string[]>([]);
  const [predictions, setPredictions] = useState<Prediction[]>([]);

  // Function to load the TFLite model and labels
  const loadModel = async () => {
    try {
      // Initialize the TFLite model instance
      const model = new Tflite();
      // Load the model from the app's assets
      model.loadModel(
        {
          model: 'dog_breed_identification.tflite', // The model file name
          numThreads: 1,
        },
        err => {
          if (err) {
            console.error('Failed to load model:', err);
          } else {
            console.log('Model loaded successfully');
            setTflite(model);
          }
        },
      );

      // Load the labels from the text file
      const labelsPath =
        RNFS.MainBundlePath + '/dog_breed_identification_labels.txt';
      const labelsContent = await RNFS.readFile(labelsPath, 'utf8');
      const labelsArray = labelsContent.split('\n');
      setLabels(labelsArray);
      console.log('Labels loaded successfully');
    } catch (error) {
      console.error('Error loading model or labels:', error);
    }
  };

  // useEffect hook to handle permissions and model loading on component mount
  useEffect(() => {
    if (!hasPermission) {
      requestPermission();
    }
    loadModel();

    // Cleanup function to close the model when the component unmounts
    return () => {
      tflite?.close();
    };
  }, [hasPermission]);

  // Function to run image classification on a photo
  const runClassification = (path: string) => {
    if (tflite && labels.length > 0) {
      tflite.runModelOnImage(
        {
          path, // The path to the image
          imageMean: 128.0,
          imageStd: 128.0,
          numResults: 3, // Get top 3 results
          threshold: 0.01,
        },
        (err, res) => {
          if (err) {
            console.error('Error running model:', err);
          } else {
            console.log('Classification results:', res);
            // Add labels to the results
            const formattedResults = res.map(item => ({
              ...item,
              label: labels[item.index] || 'Unknown',
            }));
            setPredictions(formattedResults);
          }
        },
      );
    }
  };

  // Function to handle the "Take Picture" button press
  const handleTakePicture = async () => {
    if (camera.current) {
      try {
        const photo = await camera.current.takePhoto({
          qualityPrioritization: 'speed',
          flash: 'off',
          enableShutterSound: true,
        });
        console.log('Photo taken:', photo.path);
        setPredictions([]); // Clear old predictions
        runClassification(`file://${photo.path}`);
      } catch (error) {
        console.error('Failed to take photo:', error);
      }
    }
  };

  if (device == null) {
    return <Text>Loading Camera...</Text>;
  }

  return (
    <SafeAreaView style={styles.container}>
      <View style={styles.cameraContainer}>
        <Camera
          ref={camera}
          style={StyleSheet.absoluteFill}
          device={device}
          isActive={true}
          photo={true}
        />
      </View>
      <View style={styles.bottomContainer}>
        <View style={styles.resultsContainer}>
          {predictions.length > 0 ? (
            predictions.map((p, index) => (
              <Text key={index} style={styles.resultText}>
                {`${p.label} - ${(p.confidence * 100).toFixed(2)}%`}
              </Text>
            ))
          ) : (
            <Text style={styles.resultText}>
              Point the camera at a dog and tap the button!
            </Text>
          )}
        </View>
        <TouchableOpacity style={styles.button} onPress={handleTakePicture} />
      </View>
    </SafeAreaView>
  );
}

// Styles for the UI components
const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#000',
  },
  cameraContainer: {
    flex: 2,
  },
  bottomContainer: {
    flex: 1,
    justifyContent: 'space-around',
    alignItems: 'center',
    backgroundColor: '#111',
  },
  resultsContainer: {
    padding: 20,
    alignItems: 'center',
  },
  resultText: {
    color: '#FFF',
    fontSize: 18,
    fontWeight: 'bold',
    marginBottom: 5,
  },
  button: {
    width: 80,
    height: 80,
    borderRadius: 40,
    borderWidth: 6,
    borderColor: 'white',
    backgroundColor: 'transparent',
  },
});

export default App;