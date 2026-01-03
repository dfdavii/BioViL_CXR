import React, { useState } from 'react';
import { Upload, Activity, FileText, Zap, Image, AlertCircle, CheckCircle, Loader } from 'lucide-react';

export default function BioViLWebApp() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [selectedTask, setSelectedTask] = useState('zero-shot');
  const [textPrompt, setTextPrompt] = useState('');
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [preview, setPreview] = useState(null);

  const tasks = {
    'zero-shot': {
      name: 'Zero-Shot Classification',
      icon: Zap,
      description: 'Classify pneumonia without training',
      color: 'bg-blue-500'
    },
    'phrase-grounding': {
      name: 'Phrase Grounding',
      icon: FileText,
      description: 'Localize findings from text',
      color: 'bg-green-500'
    },
    'segmentation': {
      name: 'Segmentation',
      icon: Activity,
      description: 'Segment pneumonia regions',
      color: 'bg-purple-500'
    }
  };

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      const reader = new FileReader();
      reader.onloadend = () => {
        setPreview(reader.result);
      };
      reader.readAsDataURL(file);
    }
  };

  const handleSubmit = async () => {
    if (!selectedFile) {
      alert('Please select an image first');
      return;
    }

    setLoading(true);
    setResults(null);

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      let endpoint = '';
      
      // Choose endpoint based on selected task
      if (selectedTask === 'zero-shot') {
        endpoint = 'http://localhost:8000/api/predict';
      } else if (selectedTask === 'phrase-grounding') {
        endpoint = 'http://localhost:8000/api/phrase-grounding';
        formData.append('phrase', textPrompt || 'pneumonia opacity');
      } else if (selectedTask === 'segmentation') {
        endpoint = 'http://localhost:8000/api/segmentation';
      }

      const response = await fetch(endpoint, {
        method: 'POST',
        body: formData
      });

      if (!response.ok) {
        throw new Error(`API error: ${response.status}`);
      }

      const data = await response.json();
      
      // Format the response based on task
      if (selectedTask === 'zero-shot') {
        setResults({
          prediction: data.prediction,
          confidence: data.confidence,
          scores: data.scores,
          details: data.details || `Predicted ${data.prediction} with ${(data.confidence * 100).toFixed(1)}% confidence`
        });
      } else {
        setResults(data);
      }

      setLoading(false);
    } catch (error) {
      console.error('Error:', error);
      alert('Error analyzing image: ' + error.message);
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 via-white to-purple-50">
      {/* Header */}
      <header className="bg-white shadow-md border-b-4 border-blue-500">
        <div className="max-w-7xl mx-auto px-4 py-6">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-4">
              <div className="w-12 h-12 bg-gradient-to-br from-blue-500 to-purple-600 rounded-lg flex items-center justify-center">
                <Activity className="text-white" size={28} />
              </div>
              <div>
                <h1 className="text-3xl font-bold bg-gradient-to-r from-blue-600 to-purple-600 bg-clip-text text-transparent">
                  BioViL Demo
                </h1>
                <p className="text-gray-600 text-sm">Medical Vision-Language AI</p>
              </div>
            </div>
            <div className="flex gap-3">
              <a href="https://github.com/yourusername/BioViL_CXR" target="_blank" rel="noopener noreferrer" 
                 className="px-4 py-2 bg-gray-800 text-white rounded-lg hover:bg-gray-700 transition">
                GitHub
              </a>
              <a href="https://arxiv.org/abs/2204.09817" target="_blank" rel="noopener noreferrer"
                 className="px-4 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600 transition">
                Paper
              </a>
            </div>
          </div>
        </div>
      </header>

      <div className="max-w-7xl mx-auto px-4 py-8">
        {/* Task Selection */}
        <div className="bg-white rounded-xl shadow-lg p-6 mb-8">
          <h2 className="text-2xl font-bold mb-4 text-gray-800">Select Task</h2>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {Object.entries(tasks).map(([key, task]) => {
              const Icon = task.icon;
              return (
                <button
                  key={key}
                  onClick={() => setSelectedTask(key)}
                  className={`p-6 rounded-xl border-2 transition-all ${
                    selectedTask === key
                      ? 'border-blue-500 bg-blue-50 shadow-lg scale-105'
                      : 'border-gray-200 hover:border-blue-300 hover:shadow-md'
                  }`}
                >
                  <div className={`w-12 h-12 ${task.color} rounded-lg flex items-center justify-center mb-3 mx-auto`}>
                    <Icon className="text-white" size={24} />
                  </div>
                  <h3 className="font-bold text-lg mb-2">{task.name}</h3>
                  <p className="text-sm text-gray-600">{task.description}</p>
                </button>
              );
            })}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          {/* Left Panel - Upload & Input */}
          <div className="space-y-6">
            {/* Image Upload */}
            <div className="bg-white rounded-xl shadow-lg p-6">
              <h3 className="text-xl font-bold mb-4 flex items-center gap-2">
                <Upload size={24} className="text-blue-500" />
                Upload Chest X-Ray
              </h3>
              
              <div className="border-2 border-dashed border-gray-300 rounded-xl p-8 text-center hover:border-blue-400 transition cursor-pointer">
                <input
                  type="file"
                  accept="image/*,.dcm"
                  onChange={handleFileChange}
                  className="hidden"
                  id="file-upload"
                />
                <label htmlFor="file-upload" className="cursor-pointer">
                  {preview ? (
                    <div className="space-y-4">
                      <img src={preview} alt="Preview" className="max-h-64 mx-auto rounded-lg shadow-md" />
                      <p className="text-sm text-gray-600">{selectedFile?.name}</p>
                      <button className="text-blue-500 hover:text-blue-700 text-sm font-medium">
                        Change Image
                      </button>
                    </div>
                  ) : (
                    <div className="space-y-4">
                      <div className="w-16 h-16 bg-gray-100 rounded-full flex items-center justify-center mx-auto">
                        <Image className="text-gray-400" size={32} />
                      </div>
                      <div>
                        <p className="text-lg font-medium text-gray-700">Click to upload</p>
                        <p className="text-sm text-gray-500">PNG, JPG, DICOM up to 10MB</p>
                      </div>
                    </div>
                  )}
                </label>
              </div>
            </div>

            {/* Text Input for Phrase Grounding */}
            {selectedTask === 'phrase-grounding' && (
              <div className="bg-white rounded-xl shadow-lg p-6">
                <h3 className="text-xl font-bold mb-4 flex items-center gap-2">
                  <FileText size={24} className="text-green-500" />
                  Enter Phrase
                </h3>
                <input
                  type="text"
                  value={textPrompt}
                  onChange={(e) => setTextPrompt(e.target.value)}
                  placeholder="e.g., pneumonia opacity in the lung"
                  className="w-full px-4 py-3 border-2 border-gray-300 rounded-lg focus:border-blue-500 focus:outline-none"
                />
                <div className="mt-3 flex flex-wrap gap-2">
                  {['pneumonia opacity', 'consolidation', 'lung infiltrate'].map(phrase => (
                    <button
                      key={phrase}
                      onClick={() => setTextPrompt(phrase)}
                      className="px-3 py-1 bg-gray-100 hover:bg-gray-200 rounded-full text-sm transition"
                    >
                      {phrase}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Submit Button */}
            <button
              onClick={handleSubmit}
              disabled={!selectedFile || loading}
              className={`w-full py-4 rounded-xl font-bold text-lg transition-all ${
                !selectedFile || loading
                  ? 'bg-gray-300 text-gray-500 cursor-not-allowed'
                  : 'bg-gradient-to-r from-blue-500 to-purple-600 text-white hover:shadow-xl hover:scale-105'
              }`}
            >
              {loading ? (
                <span className="flex items-center justify-center gap-2">
                  <Loader className="animate-spin" size={24} />
                  Processing...
                </span>
              ) : (
                `Run ${tasks[selectedTask].name}`
              )}
            </button>
          </div>

          {/* Right Panel - Results */}
          <div className="bg-white rounded-xl shadow-lg p-6">
            <h3 className="text-xl font-bold mb-4 flex items-center gap-2">
              <Activity size={24} className="text-purple-500" />
              Results
            </h3>

            {!results && !loading && (
              <div className="h-96 flex items-center justify-center text-gray-400">
                <div className="text-center">
                  <AlertCircle size={64} className="mx-auto mb-4 opacity-50" />
                  <p className="text-lg">Upload an image and run analysis</p>
                </div>
              </div>
            )}

            {loading && (
              <div className="h-96 flex items-center justify-center">
                <div className="text-center">
                  <Loader className="animate-spin mx-auto mb-4 text-blue-500" size={64} />
                  <p className="text-lg text-gray-600">Analyzing image...</p>
                  <p className="text-sm text-gray-500 mt-2">This may take a few seconds</p>
                </div>
              </div>
            )}

            {results && selectedTask === 'zero-shot' && (
              <div className="space-y-6">
                <div className="bg-gradient-to-r from-blue-50 to-purple-50 rounded-lg p-6 border-2 border-blue-200">
                  <div className="flex items-center justify-between mb-4">
                    <h4 className="text-2xl font-bold text-gray-800">Prediction</h4>
                    <CheckCircle className="text-green-500" size={32} />
                  </div>
                  <p className="text-4xl font-bold text-blue-600 mb-2">{results.prediction}</p>
                  <p className="text-lg text-gray-600">
                    Confidence: <span className="font-bold text-purple-600">{(results.confidence * 100).toFixed(1)}%</span>
                  </p>
                </div>

                <div>
                  <h4 className="font-bold text-lg mb-3">Class Probabilities</h4>
                  {Object.entries(results.scores).map(([label, score]) => (
                    <div key={label} className="mb-3">
                      <div className="flex justify-between mb-1">
                        <span className="text-sm font-medium">{label}</span>
                        <span className="text-sm text-gray-600">{(score * 100).toFixed(1)}%</span>
                      </div>
                      <div className="w-full bg-gray-200 rounded-full h-3">
                        <div
                          className="bg-gradient-to-r from-blue-500 to-purple-600 h-3 rounded-full transition-all"
                          style={{ width: `${score * 100}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>

                <div className="bg-blue-50 rounded-lg p-4 border-l-4 border-blue-500">
                  <p className="text-sm text-gray-700">{results.details}</p>
                </div>
              </div>
            )}

            {results && selectedTask === 'phrase-grounding' && (
              <div className="space-y-6">
                <div className="bg-green-50 rounded-lg p-4 border-2 border-green-200">
                  <h4 className="font-bold text-lg mb-2">Phrase: "{results.phrase}"</h4>
                  <p className="text-sm text-gray-600">
                    Confidence: <span className="font-bold text-green-600">{(results.confidence * 100).toFixed(1)}%</span>
                  </p>
                </div>

                {results.attention_map && (
                  <div className="border-2 border-gray-200 rounded-lg p-4">
                    <h4 className="font-bold mb-3">Attention Map</h4>
                    <img 
                      src={results.attention_map} 
                      alt="Attention heatmap" 
                      className="w-full rounded-lg"
                    />
                  </div>
                )}

                {results.max_location && (
                  <div className="bg-green-50 rounded-lg p-4">
                    <p className="text-sm font-medium text-gray-700 mb-2">Max Attention Location</p>
                    <p className="text-lg font-bold text-green-600">
                      X: {results.max_location.x}, Y: {results.max_location.y}
                    </p>
                  </div>
                )}

                <div className="bg-green-50 rounded-lg p-4 border-l-4 border-green-500">
                  <p className="text-sm text-gray-700">{results.details}</p>
                </div>
              </div>
            )}

            {results && selectedTask === 'segmentation' && (
              <div className="space-y-6">
                {/* Only show metrics if they exist */}
                {(results.iou || results.dice) && (
                  <div className="grid grid-cols-2 gap-4">
                    {results.iou && (
                      <div className="bg-purple-50 rounded-lg p-4 border-2 border-purple-200">
                        <p className="text-sm text-gray-600 mb-1">IoU Score</p>
                        <p className="text-3xl font-bold text-purple-600">{results.iou.toFixed(3)}</p>
                      </div>
                    )}
                    {results.dice && (
                      <div className="bg-blue-50 rounded-lg p-4 border-2 border-blue-200">
                        <p className="text-sm text-gray-600 mb-1">Dice Score</p>
                        <p className="text-3xl font-bold text-blue-600">{results.dice.toFixed(3)}</p>
                      </div>
                    )}
                  </div>
                )}

                {/* Show info message if this feature isn't fully implemented */}
                {results.message && (
                  <div className="bg-yellow-50 rounded-lg p-4 border-l-4 border-yellow-400">
                    <div className="flex items-start gap-3">
                      <svg className="w-6 h-6 text-yellow-600 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20">
                        <path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a1 1 0 000 2v3a1 1 0 001 1h1a1 1 0 100-2v-3a1 1 0 00-1-1H9z" clipRule="evenodd" />
                      </svg>
                      <div>
                        <p className="font-medium text-yellow-800">Feature in Development</p>
                        <p className="text-sm text-yellow-700 mt-1">{results.message}</p>
                      </div>
                    </div>
                  </div>
                )}

                {/* Segmentation mask visualization */}
                {results.segmentation_mask && (
                  <div className="border-2 border-gray-200 rounded-lg p-4">
                    <h4 className="font-bold mb-3">Segmentation Mask</h4>
                    <img 
                      src={results.segmentation_mask} 
                      alt="Segmentation overlay" 
                      className="w-full rounded-lg"
                    />
                  </div>
                )}

                {/* Segmented area */}
                {results.area && (
                  <div className="bg-purple-50 rounded-lg p-4">
                    <p className="text-sm font-medium text-gray-700 mb-2">Segmented Area</p>
                    <p className="text-2xl font-bold text-purple-600">{results.area} pixels²</p>
                  </div>
                )}

                {/* Details */}
                {results.details && (
                  <div className="bg-purple-50 rounded-lg p-4 border-l-4 border-purple-500">
                    <p className="text-sm text-gray-700">{results.details}</p>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Footer Info */}
        <div className="mt-12 bg-white rounded-xl shadow-lg p-8">
          <h3 className="text-2xl font-bold mb-4">About BioViL</h3>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div>
              <h4 className="font-bold text-blue-600 mb-2">Zero-Shot Learning</h4>
              <p className="text-sm text-gray-600">
                Classify medical images without task-specific training using vision-language alignment.
              </p>
            </div>
            <div>
              <h4 className="font-bold text-green-600 mb-2">Phrase Grounding</h4>
              <p className="text-sm text-gray-600">
                Localize anatomical findings by grounding natural language descriptions to image regions.
              </p>
            </div>
            <div>
              <h4 className="font-bold text-purple-600 mb-2">Few-Shot Segmentation</h4>
              <p className="text-sm text-gray-600">
                Achieve strong segmentation with minimal labeled data through transfer learning.
              </p>
            </div>
          </div>
          
          <div className="mt-6 pt-6 border-t border-gray-200">
            <p className="text-sm text-gray-600 text-center">
              <strong>⚠️ Research Demo Only:</strong> This is for demonstration purposes. 
              Not intended for medical diagnosis. Always consult qualified healthcare professionals.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
