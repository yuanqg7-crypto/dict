import React, { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import { GoogleGenAI, Modality, Type } from "@google/genai";
import {
  Book,
  MessageCircle,
  Volume2,
  ArrowRight,
  Sparkles,
  RotateCw,
  Search,
  ChevronLeft,
  ChevronDown,
  GraduationCap,
  Save,
  Languages,
  X,
  Send,
  Play
} from "lucide-react";

// --- Constants & Config ---

const API_KEY = process.env.API_KEY;

const LANGUAGES = [
  { code: "en", name: "English", flag: "🇺🇸" },
  { code: "zh", name: "Chinese", flag: "🇨🇳" },
  { code: "ja", name: "Japanese", flag: "🇯🇵" },
  { code: "es", name: "Spanish", flag: "🇪🇸" },
  { code: "fr", name: "French", flag: "🇫🇷" },
  { code: "de", name: "German", flag: "🇩🇪" },
  { code: "ko", name: "Korean", flag: "🇰🇷" },
  { code: "pt", name: "Portuguese", flag: "🇧🇷" },
  { code: "ru", name: "Russian", flag: "🇷🇺" },
  { code: "ar", name: "Arabic", flag: "🇸🇦" },
];

// --- Types ---

interface Example {
  target: string;
  native: string;
}

interface DictionaryResult {
  term: string;
  definition: string;
  examples: Example[];
  vibeCheck: string;
  imageUrl?: string;
  imagePrompt?: string; // Used for generation logic
}

interface SavedItem extends DictionaryResult {
  id: string;
  timestamp: number;
}

type ViewState = "onboarding" | "search" | "result" | "notebook" | "flashcards" | "story";

// --- API Helpers ---

const ai = new GoogleGenAI({ apiKey: API_KEY });

// Audio Helpers for Raw PCM Decoding
function decodeBase64(base64: string) {
  const binaryString = atob(base64);
  const len = binaryString.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  return bytes;
}

function pcmToAudioBuffer(
  data: Uint8Array,
  ctx: AudioContext,
  sampleRate: number = 24000,
  numChannels: number = 1
): AudioBuffer {
  // PCM data from Gemini is 16-bit little-endian
  const dataInt16 = new Int16Array(data.buffer);
  const frameCount = dataInt16.length / numChannels;
  const buffer = ctx.createBuffer(numChannels, frameCount, sampleRate);

  for (let channel = 0; channel < numChannels; channel++) {
    const channelData = buffer.getChannelData(channel);
    for (let i = 0; i < frameCount; i++) {
      // Normalize 16-bit integer to -1.0 to 1.0 float
      channelData[i] = dataInt16[i * numChannels + channel] / 32768.0;
    }
  }
  return buffer;
}

// Audio Helper using Web Audio API for Gemini TTS
async function playTTS(text: string) {
  try {
    const response = await ai.models.generateContent({
      model: "gemini-2.5-flash-preview-tts",
      contents: [{ parts: [{ text: text }] }],
      config: {
        responseModalities: [Modality.AUDIO],
        speechConfig: {
          voiceConfig: {
            prebuiltVoiceConfig: { voiceName: "Puck" }, // Using a neutral voice
          },
        },
      },
    });

    const base64Audio = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
    if (!base64Audio) return;

    // Use specific sample rate for Gemini TTS (usually 24000Hz)
    const AudioContextClass = window.AudioContext || (window as any).webkitAudioContext;
    const audioCtx = new AudioContextClass({ sampleRate: 24000 });
    
    // Decode manual PCM
    const pcmBytes = decodeBase64(base64Audio);
    const audioBuffer = pcmToAudioBuffer(pcmBytes, audioCtx);

    const source = audioCtx.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(audioCtx.destination);
    
    // Clean up context after playing to prevent running out of AudioContexts
    source.onended = () => {
        audioCtx.close();
    };
    
    source.start(0);
  } catch (error) {
    console.error("TTS Error:", error);
    alert("Could not play audio. Please try again.");
  }
}

// --- Components ---

const App = () => {
  // State
  const [view, setView] = useState<ViewState>("onboarding");
  const [nativeLang, setNativeLang] = useState<string>("en");
  const [targetLang, setTargetLang] = useState<string>("ja");
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [currentResult, setCurrentResult] = useState<DictionaryResult | null>(null);
  const [notebook, setNotebook] = useState<SavedItem[]>([]);
  const [story, setStory] = useState<{ title: string; content: string; translation: string } | null>(null);
  const [chatOpen, setChatOpen] = useState(false);

  // Load notebook from local storage on mount
  useEffect(() => {
    const saved = localStorage.getItem("lingovibe_notebook");
    if (saved) {
      setNotebook(JSON.parse(saved));
    }
  }, []);

  // Save notebook to local storage on change
  useEffect(() => {
    localStorage.setItem("lingovibe_notebook", JSON.stringify(notebook));
  }, [notebook]);

  // --- Handlers ---

  const handleSearch = async () => {
    if (!query.trim()) return;
    setLoading(true);
    setView("result");
    setChatOpen(false);
    setCurrentResult(null);

    try {
      // 1. Get Text Definition & Image Prompt
      // Race condition to prevent infinite loading if API hangs
      const textResponsePromise = ai.models.generateContent({
        model: "gemini-2.5-flash",
        contents: `I am a user whose native language is ${nativeLang} and I am learning ${targetLang}. 
        Explain the term "${query}". 
        
        Return a valid JSON object with the following schema:
        {
          "definition": "A concise explanation in ${nativeLang}",
          "examples": [
            { "target": "Sentence in ${targetLang}", "native": "Translation in ${nativeLang}" },
            { "target": "Sentence in ${targetLang}", "native": "Translation in ${nativeLang}" }
          ],
          "vibeCheck": "A friendly, conversational paragraph in ${nativeLang} explaining the nuance, culture, tone, or when to use this word. Like a cool friend explaining it. Be concise but fun.",
          "imagePrompt": "A creative, simple, flat-style vector illustration description representing the concept of: ${query}"
        }
        
        Do not wrap in markdown code blocks. Just return the JSON string.`,
        config: {
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              definition: { type: Type.STRING },
              examples: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    target: { type: Type.STRING },
                    native: { type: Type.STRING },
                  },
                },
              },
              vibeCheck: { type: Type.STRING },
              imagePrompt: { type: Type.STRING },
            },
          },
        },
      });

      // 60 second timeout for text generation to allow for cold starts
      const timeoutPromise = new Promise<never>((_, reject) => 
        setTimeout(() => reject(new Error("Request timed out. Please try again.")), 60000)
      );

      const textResponse = await Promise.race([textResponsePromise, timeoutPromise]) as any;
      
      // Robust JSON Parsing
      let jsonString = textResponse.text || "{}";
      // Strip markdown code blocks if present
      jsonString = jsonString.replace(/```json/g, "").replace(/```/g, "").trim();
      const textData = JSON.parse(jsonString);

      // Render text results immediately (imageUrl undefined means loading)
      const newResult = {
        term: query,
        ...textData,
        imageUrl: undefined,
      };
      
      setCurrentResult(newResult);
      setLoading(false);

      // 2. Generate Image in Background (Next Tick)
      setTimeout(async () => {
        if (!textData.imagePrompt) return;
        
        try {
            const imageRes = await ai.models.generateContent({
              model: "gemini-2.5-flash-image",
              contents: {
                parts: [{ text: textData.imagePrompt }],
              },
              config: {
                 imageConfig: {
                     aspectRatio: "1:1"
                 }
              }
            });
            
            let imageUrl = "";
            for (const part of imageRes.candidates[0].content.parts) {
                if (part.inlineData) {
                    imageUrl = `data:image/png;base64,${part.inlineData.data}`;
                    break;
                }
            }
            
            // Safely update state only if the user is still looking at the same word
            setCurrentResult(prev => {
                if (prev && prev.term === newResult.term) {
                    return { ...prev, imageUrl: imageUrl || "" }; // Empty string stops loading spinner
                }
                return prev;
            });

        } catch (imgErr) {
            console.warn("Image generation failed", imgErr);
            // Set empty string to stop loading spinner
            setCurrentResult(prev => {
                if (prev && prev.term === newResult.term) {
                    return { ...prev, imageUrl: "" };
                }
                return prev;
            });
        }
      }, 0);

    } catch (error: any) {
      console.error(error);
      alert(error.message || "Failed to fetch results. Please try again.");
      setView("search");
      setLoading(false);
    }
  };

  const handleSaveToNotebook = () => {
    if (currentResult) {
      const newItem: SavedItem = {
        ...currentResult,
        id: Date.now().toString(),
        timestamp: Date.now(),
      };
      // Avoid duplicates
      if (!notebook.some((i) => i.term === currentResult.term)) {
        setNotebook([newItem, ...notebook]);
      }
    }
  };

  const generateStory = async () => {
    if (notebook.length === 0) return;
    setLoading(true);
    try {
      const words = notebook.slice(0, 10).map((i) => i.term).join(", ");
      const response = await ai.models.generateContent({
        model: "gemini-2.5-flash",
        contents: `Create a short, fun story in ${targetLang} using these words: ${words}. 
        Also provide a title in ${targetLang} and the full translation in ${nativeLang}.
        Return JSON: { "title": "...", "content": "...", "translation": "..." }`,
        config: { responseMimeType: "application/json" }
      });
      setStory(JSON.parse(response.text));
      setView("story");
    } catch (e) {
      alert("Could not generate story.");
    } finally {
      setLoading(false);
    }
  };

  // --- Views ---

  if (view === "onboarding") {
    return (
      <div className="min-h-screen bg-white flex flex-col items-center justify-center p-8 relative overflow-hidden">
        {/* Background decorations */}
        <div className="absolute top-[-10%] right-[-10%] w-64 h-64 bg-indigo-100 rounded-full blur-3xl opacity-50"></div>
        <div className="absolute bottom-[-10%] left-[-10%] w-64 h-64 bg-purple-100 rounded-full blur-3xl opacity-50"></div>
  
        <div className="relative z-10 w-full max-w-md flex flex-col items-center">
          <div className="w-24 h-24 bg-gradient-to-br from-indigo-500 to-purple-600 rounded-3xl flex items-center justify-center shadow-xl shadow-indigo-200 mb-8 transform rotate-3">
            <Languages className="text-white w-12 h-12" />
          </div>
          
          <h1 className="text-4xl font-black text-gray-900 mb-2 tracking-tight">LingoVibe</h1>
          <p className="text-gray-500 text-lg mb-10 font-medium">Your pocket AI language buddy.</p>
  
          <div className="w-full space-y-4">
            {/* Native Language Selector */}
            <div className="relative group">
              <label className="block text-xs font-bold text-gray-400 uppercase tracking-wider mb-1 ml-1">I speak</label>
              <div className="relative bg-gray-50 hover:bg-white border-2 border-gray-100 hover:border-indigo-500 rounded-2xl p-4 flex items-center transition-all cursor-pointer group-hover:shadow-lg group-hover:shadow-indigo-100">
                 <div className="text-3xl mr-4">{LANGUAGES.find(l => l.code === nativeLang)?.flag}</div>
                 <div className="flex-1 text-left">
                    <div className="font-bold text-gray-900 text-lg">{LANGUAGES.find(l => l.code === nativeLang)?.name}</div>
                 </div>
                 <ChevronDown className="w-5 h-5 text-gray-400" />
                 <select 
                    className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
                    value={nativeLang}
                    onChange={(e) => setNativeLang(e.target.value)}
                  >
                    {LANGUAGES.map(l => <option key={l.code} value={l.code}>{l.name}</option>)}
                 </select>
              </div>
            </div>
  
            {/* Target Language Selector */}
             <div className="relative group">
              <label className="block text-xs font-bold text-gray-400 uppercase tracking-wider mb-1 ml-1">I want to learn</label>
              <div className="relative bg-gray-50 hover:bg-white border-2 border-gray-100 hover:border-purple-500 rounded-2xl p-4 flex items-center transition-all cursor-pointer group-hover:shadow-lg group-hover:shadow-purple-100">
                 <div className="text-3xl mr-4">{LANGUAGES.find(l => l.code === targetLang)?.flag}</div>
                 <div className="flex-1 text-left">
                    <div className="font-bold text-gray-900 text-lg">{LANGUAGES.find(l => l.code === targetLang)?.name}</div>
                 </div>
                 <ChevronDown className="w-5 h-5 text-gray-400" />
                 <select 
                    className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
                    value={targetLang}
                    onChange={(e) => setTargetLang(e.target.value)}
                  >
                    {LANGUAGES.map(l => <option key={l.code} value={l.code}>{l.name}</option>)}
                 </select>
              </div>
            </div>
          </div>
  
          <button
            onClick={() => setView("search")}
            className="w-full mt-10 py-4 bg-gray-900 text-white rounded-2xl font-bold text-lg shadow-xl shadow-gray-200 hover:bg-black hover:scale-[1.02] active:scale-[0.98] transition-all flex items-center justify-center gap-2"
          >
            Let's Go <ArrowRight className="w-5 h-5" />
          </button>
        </div>
      </div>
    );
  }

  const Header = ({ title, backTo }: { title?: string, backTo?: ViewState }) => (
    <div className="flex items-center justify-between p-4 bg-white sticky top-0 z-10 shadow-sm">
      {backTo ? (
        <button onClick={() => setView(backTo)} className="p-2 rounded-full hover:bg-gray-100">
          <ChevronLeft className="w-6 h-6 text-gray-700" />
        </button>
      ) : (
        <div className="w-10"></div>
      )}
      <h2 className="font-bold text-lg text-gray-800">{title || "LingoVibe"}</h2>
      <button 
        onClick={() => setView("notebook")}
        className="p-2 rounded-full hover:bg-gray-100 relative"
      >
        <Book className="w-6 h-6 text-gray-700" />
        {notebook.length > 0 && (
            <span className="absolute top-1 right-1 w-2.5 h-2.5 bg-red-500 rounded-full border-2 border-white"></span>
        )}
      </button>
    </div>
  );

  if (loading) {
    return (
      <div className="min-h-screen flex flex-col items-center justify-center bg-white">
        <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-indigo-600 mb-4"></div>
        <p className="text-gray-500 font-medium animate-pulse">Consulting the linguistic spirits...</p>
      </div>
    );
  }

  if (view === "search") {
    const targetLangObj = LANGUAGES.find(l => l.code === targetLang);

    return (
      <div className="min-h-screen bg-gray-50 flex flex-col relative overflow-hidden">
         {/* Decorative BG */}
         <div className="absolute top-0 left-0 w-full h-64 bg-gradient-to-b from-indigo-600 to-indigo-500 rounded-b-[3rem] z-0 shadow-lg"></div>
        
        <div className="relative z-10 flex-1 flex flex-col p-6 pt-12 max-w-lg mx-auto w-full">
            {/* Header Greeting */}
            <div className="flex justify-between items-start mb-8 text-white">
                <div>
                    <h2 className="text-3xl font-black mb-1">Hello!</h2>
                    <p className="opacity-90 font-medium">Ready to master {targetLangObj?.name}?</p>
                </div>
                 <div className="w-12 h-12 bg-white/20 backdrop-blur-md rounded-2xl flex items-center justify-center text-2xl border border-white/30 shadow-inner">
                    {targetLangObj?.flag}
                </div>
            </div>

            {/* Search Box - Floating Card */}
            <div className="bg-white p-2 rounded-3xl shadow-xl shadow-indigo-900/10 mb-8 transform transition-transform focus-within:scale-105">
                <div className="relative">
                    <input
                        type="text"
                        value={query}
                        onChange={(e) => setQuery(e.target.value)}
                        onKeyDown={(e) => e.key === 'Enter' && handleSearch()}
                        placeholder="Type a word to search..."
                        className="w-full p-4 pr-14 rounded-2xl bg-gray-50 border-none focus:bg-white focus:ring-2 ring-indigo-100 outline-none text-lg font-medium text-gray-800 placeholder-gray-400 transition-all"
                    />
                    <button 
                        onClick={handleSearch}
                        className="absolute right-2 top-2 bottom-2 aspect-square bg-indigo-600 text-white rounded-xl hover:bg-indigo-700 transition-colors flex items-center justify-center shadow-md shadow-indigo-200"
                    >
                        <Search className="w-6 h-6" />
                    </button>
                </div>
            </div>

            {/* Feature Cards Grid */}
            <h3 className="text-gray-900 font-bold text-lg mb-4 flex items-center gap-2">
                <Sparkles className="w-5 h-5 text-yellow-500" /> 
                Activities
            </h3>
            
            <div className="grid grid-cols-2 gap-4">
                 <button onClick={() => setView("notebook")} className="bg-white p-5 rounded-3xl shadow-sm border border-gray-100 hover:border-indigo-200 hover:shadow-md transition-all text-left group">
                    <div className="w-12 h-12 bg-orange-100 text-orange-600 rounded-2xl flex items-center justify-center mb-4 group-hover:scale-110 transition-transform">
                        <Book className="w-6 h-6" />
                    </div>
                    <div className="font-bold text-gray-800 text-lg">Notebook</div>
                    <div className="text-gray-400 text-sm font-medium">{notebook.length} words saved</div>
                </button>

                 <button 
                    onClick={() => { if(notebook.length > 0) setView("flashcards") }} 
                    className={`p-5 rounded-3xl shadow-sm border text-left transition-all group ${notebook.length > 0 ? 'bg-white border-gray-100 hover:border-green-200 hover:shadow-md cursor-pointer' : 'bg-gray-100 border-transparent opacity-60 cursor-not-allowed'}`}
                >
                    <div className={`w-12 h-12 rounded-2xl flex items-center justify-center mb-4 transition-transform group-hover:scale-110 ${notebook.length > 0 ? 'bg-green-100 text-green-600' : 'bg-gray-200 text-gray-400'}`}>
                        <RotateCw className="w-6 h-6" />
                    </div>
                    <div className="font-bold text-gray-800 text-lg">Review</div>
                    <div className="text-gray-400 text-sm font-medium">Flashcards</div>
                </button>
            </div>
            
            {/* Empty State / Tip */}
            <div className="mt-8 p-6 rounded-3xl bg-indigo-50 border border-indigo-100 text-center">
                 <p className="text-indigo-800 font-medium text-sm">
                    ✨ <strong>Pro Tip:</strong> Search for specific phrases like "coffee order" to get cultural context!
                 </p>
            </div>
        </div>
      </div>
    );
  }

  if (view === "result" && currentResult) {
    return (
      <div className="min-h-screen bg-[#f3f4f6] pb-24 relative">
        <Header backTo="search" title="Definition" />
        
        <div className="p-4 space-y-4 max-w-lg mx-auto">
            {/* Main Word Card */}
            <div className="bg-white rounded-3xl p-6 shadow-sm">
                <div className="flex justify-between items-start mb-4">
                    <h1 className="text-4xl font-extrabold text-gray-900">{currentResult.term}</h1>
                    <button 
                        onClick={() => playTTS(currentResult.term)}
                        className="p-3 bg-indigo-50 text-indigo-600 rounded-full hover:bg-indigo-100 transition-colors"
                    >
                        <Volume2 className="w-6 h-6" />
                    </button>
                </div>
                
                {/* Image or Loading Skeleton */}
                {currentResult.imageUrl ? (
                    <div className="w-full aspect-square rounded-2xl bg-gray-100 mb-4 overflow-hidden shadow-inner relative group">
                        <img src={currentResult.imageUrl} alt={currentResult.term} className="w-full h-full object-cover transition-transform duration-700 hover:scale-105" />
                        <div className="absolute inset-0 bg-black/0 group-hover:bg-black/10 transition-colors pointer-events-none" />
                    </div>
                ) : currentResult.imageUrl === undefined ? (
                    <div className="w-full aspect-square rounded-2xl bg-gray-50 mb-4 flex flex-col items-center justify-center border-2 border-dashed border-gray-200 animate-pulse">
                        <Sparkles className="w-8 h-8 text-indigo-300 mb-2 animate-bounce" />
                        <p className="text-xs text-gray-400 font-bold uppercase tracking-widest">Painting...</p>
                    </div>
                ) : null}
                
                <p className="text-xl font-medium text-gray-700 border-l-4 border-indigo-500 pl-4 py-1">
                    {currentResult.definition}
                </p>
            </div>

            {/* Vibe Check */}
            <div className="bg-gradient-to-br from-indigo-500 to-purple-600 rounded-3xl p-6 text-white shadow-lg relative overflow-hidden">
                <Sparkles className="absolute top-4 right-4 text-white opacity-20 w-12 h-12" />
                <h3 className="font-bold text-lg mb-2 flex items-center gap-2">
                    <MessageCircle className="w-5 h-5" />
                    Vibe Check
                </h3>
                <p className="text-indigo-50 leading-relaxed font-medium">
                    {currentResult.vibeCheck}
                </p>
            </div>

            {/* Examples */}
            <div className="bg-white rounded-3xl p-6 shadow-sm">
                <h3 className="font-bold text-gray-400 text-sm uppercase tracking-wider mb-4">Examples</h3>
                <div className="space-y-6">
                    {currentResult.examples.map((ex, idx) => (
                        <div key={idx} className="relative pl-0">
                            <div className="flex gap-3 mb-1">
                                <button 
                                    onClick={() => playTTS(ex.target)}
                                    className="mt-1 flex-shrink-0 w-8 h-8 flex items-center justify-center rounded-full bg-gray-100 text-gray-600 hover:bg-indigo-100 hover:text-indigo-600"
                                >
                                    <Volume2 className="w-4 h-4" />
                                </button>
                                <div>
                                    <p className="text-lg font-bold text-gray-800 leading-tight">{ex.target}</p>
                                    <p className="text-gray-500 mt-1">{ex.native}</p>
                                </div>
                            </div>
                        </div>
                    ))}
                </div>
            </div>
        </div>

        {/* Floating Actions */}
        <div className="fixed bottom-6 right-6 flex flex-col gap-3">
             <button 
                onClick={handleSaveToNotebook}
                className="w-14 h-14 bg-white text-gray-800 rounded-full shadow-lg flex items-center justify-center hover:bg-gray-50 border border-gray-100"
             >
                <Save className="w-6 h-6" />
             </button>
             <button 
                onClick={() => setChatOpen(true)}
                className="w-14 h-14 bg-indigo-600 text-white rounded-full shadow-lg shadow-indigo-300 flex items-center justify-center hover:bg-indigo-700 hover:scale-105 transition-all"
             >
                <MessageCircle className="w-6 h-6" />
            </button>
        </div>

        {/* Chat Overlay */}
        {chatOpen && <ChatOverlay term={currentResult.term} onClose={() => setChatOpen(false)} nativeLang={nativeLang} targetLang={targetLang} />}
      </div>
    );
  }

  if (view === "notebook") {
    return (
      <div className="min-h-screen bg-gray-50">
        <Header backTo="search" title="Notebook" />
        <div className="p-4 pb-24">
            {notebook.length === 0 ? (
                <div className="text-center mt-20 text-gray-400">
                    <Book className="w-16 h-16 mx-auto mb-4 opacity-50" />
                    <p>Your notebook is empty.</p>
                </div>
            ) : (
                <div className="grid grid-cols-2 gap-4">
                    {notebook.map((item) => (
                        <div key={item.id} onClick={() => { setCurrentResult(item); setView("result"); }} className="bg-white p-4 rounded-2xl shadow-sm border border-gray-100 cursor-pointer hover:shadow-md transition-shadow">
                            {item.imageUrl ? (
                                <img src={item.imageUrl} className="w-full h-24 object-cover rounded-xl mb-3" />
                            ) : (
                                <div className="w-full h-24 bg-indigo-50 rounded-xl mb-3 flex items-center justify-center text-indigo-200">
                                    <Languages />
                                </div>
                            )}
                            <h3 className="font-bold text-gray-800">{item.term}</h3>
                            <p className="text-xs text-gray-500 line-clamp-2 mt-1">{item.definition}</p>
                        </div>
                    ))}
                </div>
            )}
        </div>
        
        {notebook.length > 0 && (
             <div className="fixed bottom-0 left-0 w-full p-4 bg-white border-t border-gray-100 flex gap-3">
                <button onClick={() => setView("flashcards")} className="flex-1 bg-indigo-100 text-indigo-700 py-3 rounded-xl font-bold flex items-center justify-center gap-2">
                    <RotateCw className="w-5 h-5" /> Study
                </button>
                <button onClick={generateStory} className="flex-1 bg-indigo-600 text-white py-3 rounded-xl font-bold flex items-center justify-center gap-2 shadow-lg shadow-indigo-200">
                    <Sparkles className="w-5 h-5" /> Story Mode
                </button>
             </div>
        )}
      </div>
    );
  }

  if (view === "story" && story) {
      return (
          <div className="min-h-screen bg-[#f8f9fa]">
              <Header backTo="notebook" title="AI Story" />
              <div className="p-6 max-w-lg mx-auto">
                  <div className="bg-white rounded-3xl p-8 shadow-sm space-y-6">
                      <h1 className="text-2xl font-extrabold text-indigo-600">{story.title}</h1>
                      <div className="space-y-4">
                          <p className="text-lg leading-relaxed text-gray-800 font-medium">
                              {story.content}
                          </p>
                          <hr className="border-gray-100" />
                          <p className="text-gray-500 italic">
                              {story.translation}
                          </p>
                      </div>
                      <button onClick={() => playTTS(story.content)} className="w-full py-3 bg-gray-100 rounded-xl font-bold text-gray-600 flex items-center justify-center gap-2 hover:bg-gray-200">
                          <Volume2 className="w-5 h-5" /> Listen to Story
                      </button>
                  </div>
              </div>
          </div>
      )
  }

  if (view === "flashcards") {
      return <FlashcardMode items={notebook} onClose={() => setView("notebook")} />
  }

  return null;
};

// --- Sub-components ---

const ChatOverlay = ({ term, onClose, nativeLang, targetLang }: { term: string, onClose: () => void, nativeLang: string, targetLang: string }) => {
    const [messages, setMessages] = useState<{role: 'user'|'model', text: string}[]>([]);
    const [input, setInput] = useState("");
    const [isTyping, setIsTyping] = useState(false);
    const scrollRef = useRef<HTMLDivElement>(null);
    
    // Initialize chat session
    const chatSession = useRef<any>(null);

    useEffect(() => {
        const initChat = async () => {
             chatSession.current = ai.chats.create({
                model: 'gemini-2.5-flash',
                config: {
                    systemInstruction: `You are a helpful, fun language tutor. The user is asking about the word "${term}". 
                    Native Language: ${nativeLang}. Target Language: ${targetLang}. 
                    Keep answers short, friendly, and helpful. Focus on usage and nuance.`,
                }
            });
            // Initial greeting
            setMessages([{role: 'model', text: `Hi! Ask me anything about "${term}".`}]);
        };
        initChat();
    }, [term]);

    useEffect(() => {
        if(scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }, [messages]);

    const send = async () => {
        if(!input.trim() || !chatSession.current) return;
        const msg = input;
        setInput("");
        setMessages(prev => [...prev, {role: 'user', text: msg}]);
        setIsTyping(true);
        try {
            const result = await chatSession.current.sendMessage({ message: msg });
            setMessages(prev => [...prev, {role: 'model', text: result.text}]);
        } catch(e) {
            console.error(e);
        } finally {
            setIsTyping(false);
        }
    }

    return (
        <div className="fixed inset-0 z-50 flex items-end sm:items-center justify-center bg-black/50 backdrop-blur-sm">
            <div className="bg-white w-full sm:w-[400px] h-[80vh] sm:h-[600px] sm:rounded-3xl rounded-t-3xl flex flex-col shadow-2xl overflow-hidden">
                <div className="p-4 border-b border-gray-100 flex justify-between items-center bg-indigo-600 text-white">
                    <h3 className="font-bold flex items-center gap-2">
                        <MessageCircle className="w-5 h-5" /> Chat about "{term}"
                    </h3>
                    <button onClick={onClose}><X className="w-6 h-6" /></button>
                </div>
                
                <div className="flex-1 overflow-y-auto p-4 space-y-4 bg-gray-50" ref={scrollRef}>
                    {messages.map((m, i) => (
                        <div key={i} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                            <div className={`max-w-[80%] p-3 rounded-2xl text-sm ${m.role === 'user' ? 'bg-indigo-600 text-white rounded-br-none' : 'bg-white text-gray-800 shadow-sm rounded-bl-none border border-gray-100'}`}>
                                {m.text}
                            </div>
                        </div>
                    ))}
                    {isTyping && <div className="text-xs text-gray-400 ml-2">AI is typing...</div>}
                </div>

                <div className="p-3 bg-white border-t border-gray-100 flex gap-2">
                    <input 
                        className="flex-1 bg-gray-100 rounded-xl px-4 py-3 outline-none focus:ring-2 ring-indigo-500/50"
                        placeholder="Ask a question..."
                        value={input}
                        onChange={e => setInput(e.target.value)}
                        onKeyDown={e => e.key === 'Enter' && send()}
                    />
                    <button onClick={send} className="p-3 bg-indigo-600 text-white rounded-xl hover:bg-indigo-700">
                        <Send className="w-5 h-5" />
                    </button>
                </div>
            </div>
        </div>
    )
}

const FlashcardMode = ({ items, onClose }: { items: SavedItem[], onClose: () => void }) => {
    const [index, setIndex] = useState(0);
    const [flipped, setFlipped] = useState(false);
    
    const current = items[index];

    const next = (e: React.MouseEvent) => {
        e.stopPropagation();
        setFlipped(false);
        setTimeout(() => setIndex((index + 1) % items.length), 200);
    }
    
    const prev = (e: React.MouseEvent) => {
        e.stopPropagation();
        setFlipped(false);
        setTimeout(() => setIndex((index - 1 + items.length) % items.length), 200);
    }

    return (
        <div className="fixed inset-0 bg-gray-900 z-50 flex flex-col items-center justify-center p-6">
            <button onClick={onClose} className="absolute top-6 left-6 text-white/50 hover:text-white">
                <X className="w-8 h-8" />
            </button>
            
            <div className="w-full max-w-sm aspect-[3/4] perspective-1000" onClick={() => setFlipped(!flipped)}>
                 <div className={`flip-card w-full h-full relative ${flipped ? 'flipped' : ''}`}>
                    <div className="flip-card-inner">
                        {/* Front */}
                        <div className="flip-card-front bg-white rounded-3xl p-8 flex flex-col items-center justify-center gap-6 shadow-2xl">
                             {current.imageUrl && (
                                 <img src={current.imageUrl} className="w-32 h-32 rounded-full object-cover border-4 border-indigo-100" />
                             )}
                             <h2 className="text-4xl font-extrabold text-gray-900 text-center">{current.term}</h2>
                             <p className="text-gray-400 text-sm mt-4">Tap to reveal</p>
                        </div>
                        
                        {/* Back */}
                        <div className="flip-card-back bg-indigo-600 text-white rounded-3xl p-8 flex flex-col items-center justify-center gap-6 shadow-2xl">
                             <h3 className="text-2xl font-bold text-center">{current.definition}</h3>
                             <div className="w-full h-px bg-white/20 my-2"></div>
                             {current.examples[0] && (
                                 <div className="text-center">
                                     <p className="font-medium text-lg mb-1">"{current.examples[0].target}"</p>
                                     <p className="text-indigo-200 text-sm">{current.examples[0].native}</p>
                                 </div>
                             )}
                        </div>
                    </div>
                 </div>
            </div>

            <div className="flex gap-8 mt-10">
                <button onClick={prev} className="p-4 bg-white/10 rounded-full text-white hover:bg-white/20 backdrop-blur-md">
                    <ChevronLeft className="w-8 h-8" />
                </button>
                <div className="text-white font-mono mt-4 opacity-50">{index + 1} / {items.length}</div>
                <button onClick={next} className="p-4 bg-white/10 rounded-full text-white hover:bg-white/20 backdrop-blur-md">
                    <ArrowRight className="w-8 h-8" />
                </button>
            </div>
        </div>
    )
}


const root = createRoot(document.getElementById("root")!);
root.render(<App />);