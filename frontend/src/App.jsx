import React, { useState, useRef, useEffect } from 'react';
import { useReactMediaRecorder } from "react-media-recorder";
import axios from 'axios';
import './App.css';

function App() {
  const [step, setStep] = useState(1);
  const [formData, setFormData] = useState({ track: 'React', level: 'Junior', language: 'en' });
  const [question, setQuestion] = useState("");
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [activeTab, setActiveTab] = useState('vision');

  const isArabic = formData.language === 'ar';
  const { status, startRecording, stopRecording, mediaBlobUrl, previewStream } = useReactMediaRecorder({ video: true, audio: true });

  // --- 1. Generate Question ---
  const handleStartInterview = async () => {
    setLoading(true);
    const form = new FormData();
    form.append('track', formData.track);
    form.append('level', formData.level);
    form.append('language', formData.language);

    try {
      const res = await axios.post('http://localhost:5000/generate-question', form);
      setQuestion(res.data.question);
      setStep(2); 
    } catch (err) {
      alert("Error generating question. Check backend.");
    } finally {
      setLoading(false);
    }
  };

  // --- 2. Analyze Video ---
  const handleAnalyze = async () => {
    if (!mediaBlobUrl) return;
    setLoading(true);
    
    const videoBlob = await fetch(mediaBlobUrl).then(r => r.blob());
    const videoFile = new File([videoBlob], "interview.mp4", { type: "video/mp4" });

    const createForm = () => {
        const form = new FormData();
        form.append('file', videoFile);
        return form;
    }
    const contentForm = createForm();
    contentForm.append('question', question);
    contentForm.append('language', formData.language);

    try {
        console.log("🚀 Sending requests...");
        const [faceRes, bodyRes, attireRes, eyeRes, contentRes] = await Promise.all([
            axios.post('http://localhost:5000/analyze/face', createForm()),
            axios.post('http://localhost:5000/analyze/body', createForm()),
            axios.post('http://localhost:5000/analyze/attire', createForm()),
            axios.post('http://localhost:5000/analyze/eye', createForm()),
            axios.post('http://localhost:5000/analyze/content', contentForm)
        ]);

        const speechData = contentRes.data.speech_analysis || {};

        setResults({
            vision: {
                emotions: faceRes.data,
                body: bodyRes.data.body,
                hand: bodyRes.data.hand,
                attire: attireRes.data,
                eye_contact: eyeRes.data
            },
            speech: {
                transcript: contentRes.data.transcript,
                wpm: speechData.wpm || 0,
                wpm_feedback: speechData.wpm_feedback || "N/A",
                tone: speechData.tone || "N/A",
                pause_ratio: speechData.pause_ratio || 0,
                speech_pattern: speechData.speech_pattern || "N/A"
            },
            content: contentRes.data.analysis
        });
        setStep(3); 

    } catch (err) {
        console.error("❌ Error:", err);
        alert("Analysis failed.");
    } finally {
        setLoading(false);
    }
  };

  const VideoPreview = ({ stream }) => {
    const videoRef = useRef(null);
    useEffect(() => {
      if (videoRef.current && stream) videoRef.current.srcObject = stream;
    }, [stream]);
    return <video ref={videoRef} autoPlay muted style={{ width: '100%', borderRadius: '10px', background: 'black' }} />;
  };

  return (
    <div className={`app-container ${isArabic ? 'rtl-mode' : ''}`}>
      <header style={{textAlign: 'center', marginBottom: '40px'}}>
        <h1>🤖 AI Interview Coach</h1>
      </header>

      {step === 1 && (
        <div className="section-card" style={{textAlign: 'center', maxWidth: '600px', margin: '0 auto'}}>
          <h2>{isArabic ? "إعداد المقابلة" : "Setup Interview"}</h2>
          <div className="setup-form">
            <select onChange={(e) => setFormData({...formData, track: e.target.value})}><option value="React">React Developer</option><option value="Python">Python Developer</option><option value="HR">HR / Soft Skills</option></select>
            <select onChange={(e) => setFormData({...formData, level: e.target.value})}><option value="Junior">Junior</option><option value="Senior">Senior</option></select>
            <select onChange={(e) => setFormData({...formData, language: e.target.value})}><option value="en">English</option><option value="ar">Arabic</option></select>
          </div>
          <button className="btn-primary" onClick={handleStartInterview} disabled={loading}>{loading ? "Generating..." : "Start Interview"}</button>
        </div>
      )}

      {step === 2 && (
        <div className="section-card" style={{textAlign: 'center', maxWidth: '800px', margin: '0 auto'}}>
          <h3>{isArabic ? "السؤال:" : "Question:"}</h3>
          <h2 style={{color: '#2563eb', marginBottom: '30px'}}>"{question}"</h2>
          <div style={{maxWidth: '600px', margin: '0 auto 20px'}}>
            {status === 'recording' ? <VideoPreview stream={previewStream} /> : status === 'stopped' ? <video src={mediaBlobUrl} controls style={{width: '100%'}} /> : <div style={{height:'300px', background:'#000', color:'white', display:'flex', alignItems:'center', justifyContent:'center'}}>Camera Ready</div>}
          </div>
          <div style={{display: 'flex', gap: '20px', justifyContent: 'center'}}>
            {status !== 'recording' && <button className="btn-primary" onClick={startRecording}>🔴 Start</button>}
            {status === 'recording' && <button className="btn-danger" onClick={stopRecording}>⏹ Stop</button>}
            {status === 'stopped' && <button className="btn-primary" onClick={handleAnalyze} disabled={loading}>{loading ? "Analyzing..." : "🚀 Analyze Answer"}</button>}
          </div>
        </div>
      )}

      {step === 3 && results && (
        <div className="dashboard-container">
          
          <div className="control-bar">
            <button className={`tab-btn ${activeTab === 'vision' ? 'active' : ''}`} onClick={() => setActiveTab('vision')}>👤 {isArabic ? "لغة الجسد" : "Body"}</button>
            <button className={`tab-btn ${activeTab === 'eye' ? 'active' : ''}`} onClick={() => setActiveTab('eye')}>👁️ {isArabic ? "تواصل بصري" : "Eye Contact"}</button>
            <button className={`tab-btn ${activeTab === 'face' ? 'active' : ''}`} onClick={() => setActiveTab('face')}>😊 {isArabic ? "تعابير الوجه" : "Face"}</button>
            <button className={`tab-btn ${activeTab === 'speech' ? 'active' : ''}`} onClick={() => setActiveTab('speech')}>🎙️ {isArabic ? "الصوت" : "Speech"}</button>
            <button className={`tab-btn ${activeTab === 'content' ? 'active' : ''}`} onClick={() => setActiveTab('content')}>🧠 {isArabic ? "المحتوى" : "Content"}</button>
          </div>

          <div className="result-content">
            
            {/* Vision Tab */}
            {activeTab === 'vision' && (
              <div className="section-card">
                <h3 className="section-title text-center">{isArabic ? "لغة الجسد والمظهر" : "Body Language & Posture"}</h3>
                <div className="stats-grid">
                    <div className="stat-card"><span className="stat-icon">🔥</span><span className="stat-label">{isArabic ? "التفاعل" : "Engagement"}</span><span className="stat-value" style={{color: '#f59e0b'}}>{results.vision?.body?.engagement_score || 0}%</span></div>
                    <div className="stat-card"><span className="stat-icon">⚖️</span><span className="stat-label">{isArabic ? "التوازن" : "Balance"}</span><span className="stat-value" style={{color: '#3b82f6'}}>{results.vision?.body?.posture_balance}</span></div>
                    <div className="stat-card"><span className="stat-icon">👐</span><span className="stat-label">{isArabic ? "يد مفتوحة" : "Open Hands"}</span><span className="stat-value" style={{color: '#16a34a'}}>{results.vision?.hand?.open_score || 0}%</span></div>
                    <div className="stat-card"><span className="stat-icon">🧘</span><span className="stat-label">{isArabic ? "وضعية الجسم" : "Body Openness"}</span><span className="stat-value" style={{color: '#1e293b'}}>{results.vision?.body?.body_openness || "Normal"}</span></div>
                    <div className="stat-card"><span className="stat-icon">🙅</span><span className="stat-label">{isArabic ? "تكتيف الذراعين" : "Crossed Arms"}</span><span className="stat-value" style={{color: results.vision?.body?.crossed_arms_detected ? '#dc2626' : '#22c55e'}}>{results.vision?.body?.crossed_arms_detected ? (isArabic ? "نعم" : "Yes") : (isArabic ? "لا" : "No")}</span></div>
                    <div className="stat-card"><span className="stat-icon">✋</span><span className="stat-label">{isArabic ? "لمس الوجه" : "Face Touches"}</span><span className="stat-value" style={{color: results.vision?.body?.face_touch_count > 0 ? '#dc2626' : '#16a34a'}}>{results.vision?.body?.face_touch_count > 0 ? (isArabic ? "نعم" : "Yes") : (isArabic ? "لا" : "No")}</span></div>
                    <div className="stat-card"><span className="stat-icon">👔</span><span className="stat-label">{isArabic ? "المظهر" : "Attire"}</span><span className="stat-value" style={{color: results.vision?.attire?.is_formal ? '#22c55e' : '#ea580c'}}>{results.vision?.attire?.status || "Unknown"}</span></div>
                    <div className="stat-card"><span className="stat-icon">✊</span><span className="stat-label">{isArabic ? "يد مغلقة" : "Hand Closed"}</span><span className="stat-value" style={{color: results.vision?.hand?.clasped_score > 50 ? '#dc2626' : '#64748b'}}>{results.vision?.hand?.clasped_score || 0}%</span></div>
                </div>
                <div className="coach-feedback-section">
                    <h4>💡 {isArabic ? "ملاحظات المدرب:" : "Coach's Actionable Feedback:"}</h4>
                    {results.vision?.body?.engagement_score < 30 && <div className="feedback-item warning">⚡ {isArabic ? "طاقة منخفضة." : "Low Energy Detected."}</div>}
                    {results.vision?.body?.crossed_arms_detected && <div className="feedback-item warning">🙅 {isArabic ? "تجنب تكتيف الذراعين." : "Avoid crossing your arms."}</div>}
                </div>
              </div>
            )}

            {/* Eye Contact Tab */}
            {activeTab === 'eye' && (
              <div className="section-card" style={{backgroundColor: '#fdf2f2', border: '1px solid #fecaca'}}>
                  <h3 className="section-title text-center" style={{color: '#991b1b'}}>👁️ {isArabic ? "تحليل التواصل البصري" : "Eye Contact Analysis"}</h3>
                  <div style={{display: 'flex', justifyContent: 'space-around', alignItems: 'center'}}>
                      <div style={{textAlign: 'center'}}><div style={{fontSize: '3rem', fontWeight: 'bold', color: '#b91c1c'}}>{results.vision?.eye_contact?.score}%</div></div>
                      <div style={{textAlign: 'center'}}><div style={{fontSize: '1.8rem', fontWeight: 'bold', color: '#991b1b'}}>{results.vision?.eye_contact?.grade}</div></div>
                  </div>
                  <div style={{marginTop: '20px', backgroundColor: 'white', padding: '15px', borderRadius: '8px', borderLeft: '5px solid #ef4444'}}>
                      <strong style={{color: '#b91c1c'}}>💡 {isArabic ? "نصيحة:" : "Advice:"}</strong>
                      <p>{results.vision?.eye_contact?.advice}</p>
                  </div>
              </div>
            )}

            {/* Face Tab */}
            {activeTab === 'face' && (
              <div className="section-card">
                <h3 className="section-title text-center">{isArabic ? "تعابير الوجه" : "Facial Expressions"}</h3>
                {results.vision?.emotions ? (
                  <div className="emotions-grid" style={{ display: 'flex', justifyContent: 'space-around', gap: '20px', flexWrap: 'wrap' }}>
                      <div className="emotion-card positive" style={{ flex: 1, minWidth: '150px' }}><div className="emoji-icon">🤩</div><span className="emotion-label">{isArabic ? "إيجابي" : "Positive"}</span><span className="emotion-value">{results.vision.emotions.positive}%</span></div>
                      <div className="emotion-card neutral" style={{ flex: 1, minWidth: '150px' }}><div className="emoji-icon">😐</div><span className="emotion-label">{isArabic ? "محايد" : "Neutral"}</span><span className="emotion-value">{results.vision.emotions.neutral}%</span></div>
                      <div className="emotion-card negative" style={{ flex: 1, minWidth: '150px' }}><div className="emoji-icon">😟</div><span className="emotion-label">{isArabic ? "سلبي" : "Negative"}</span><span className="emotion-value">{results.vision.emotions.negative}%</span></div>
                  </div>
                ) : <p className="text-center">No Data</p>}
              </div>
            )}

            {/* Speech Tab */}
            {activeTab === 'speech' && (
              <div className="section-card">
                <h3 className="section-title text-center">{isArabic ? "تحليل الصوت والكلام" : "Speech Analysis"}</h3>
                <div className="stats-grid">
                    <div className="stat-card"><span className="stat-icon">🗣️</span><span className="stat-label">{isArabic ? "سرعة التحدث" : "PACE"}</span><div className="stat-value">{results.speech?.wpm}</div></div>
                    <div className="stat-card"><span className="stat-icon">🎙️</span><span className="stat-label">{isArabic ? "النبرة" : "TONE"}</span><div className="stat-value" style={{fontSize:'1rem'}}>{results.speech?.tone?.split(' ')[0]}</div></div>
                    <div className="stat-card"><span className="stat-icon">⏸️</span><span className="stat-label">{isArabic ? "التوقف" : "PAUSES"}</span><div className="stat-value">{results.speech?.pause_ratio}%</div></div>
                </div>
                <div style={{marginTop: '20px', padding: '15px', background: '#f8fafc', borderRadius: '10px', textAlign: isArabic ? 'right' : 'left'}}>
                    <strong>{isArabic ? "النص:" : "Transcript:"}</strong> <p>"{results.speech?.transcript}"</p>
                </div>
              </div>
            )}

            {/* ==========================
                5. CONTENT TAB (Updated to Match Screenshot)
               ========================== */}
            {activeTab === 'content' && (
                <div className={`section-card ${isArabic ? 'rtl-content' : ''}`} style={{borderTop: '5px solid #8b5cf6'}}>
                    
                    {/* Header: Title & Score */}
                    <div style={{display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '25px', flexDirection: isArabic ? 'row-reverse' : 'row'}}>
                        <h3 className="section-title" style={{marginBottom: 0, fontSize: '1.5rem', color: '#1e293b'}}>
                            {isArabic ? "المدرب الذكي (المحتوى)" : "Smart AI Coach"}
                        </h3>
                        {/* Purple Score Pill */}
                        <div style={{background: '#8b5cf6', color: 'white', padding: '8px 25px', borderRadius: '50px', fontWeight: 'bold', fontSize: '1.2rem', boxShadow: '0 4px 6px -1px rgba(139, 92, 246, 0.3)'}}>
                            {results.content?.score}/100
                        </div>
                    </div>

                    {/* Feedback Box (White) */}
                    <div style={{background: '#fff', padding: '25px', borderRadius: '12px', border: '1px solid #e2e8f0', boxShadow: '0 2px 8px rgba(0,0,0,0.05)', marginBottom: '25px', textAlign: isArabic ? 'right' : 'left'}}>
                        <strong style={{color: '#db2777', marginBottom:'12px', fontSize: '1.1rem', display: 'flex', alignItems: 'center', gap: '8px', flexDirection: isArabic ? 'row' : 'row-reverse'}}>
                            📢 {isArabic ? "التعليق العام:" : "General Feedback:"}
                        </strong>
                        <p style={{lineHeight: '1.8', fontSize: '1.05rem', color: '#334155', margin: 0}}>
                            {results.content?.feedback}
                        </p>
                    </div>

                    {/* Split Grid (Tips & Ideal Answer) */}
                    <div style={{display: 'grid', gap: '20px', gridTemplateColumns: '1fr 1fr'}}>
                        
                        {/* Tips (Yellow) */}
                        <div style={{background: '#fefce8', padding: '20px', borderRadius: '12px', border: '1px solid #fef9c3', textAlign: isArabic ? 'right' : 'left'}}>
                            <strong style={{color: '#b45309', display:'block', marginBottom:'15px', fontSize: '1.1rem'}}>
                                💡 {isArabic ? "نصائح للتحسين:" : "Tips to Improve:"}
                            </strong>
                            <ul style={{margin: 0, paddingRight: isArabic ? '20px' : '0', paddingLeft: isArabic ? '0' : '20px', color: '#78350f'}}>
                                {results.content?.tips?.map((tip, i) => (
                                    <li key={i} style={{marginBottom: '10px', lineHeight: '1.6'}}>{tip}</li>
                                ))}
                            </ul>
                        </div>

                        {/* Ideal Answer (Green) */}
                        <div style={{background: '#f0fdf4', padding: '20px', borderRadius: '12px', border: '1px solid #dcfce7', textAlign: isArabic ? 'right' : 'left'}}>
                            <strong style={{color: '#15803d', display:'block', marginBottom:'15px', fontSize: '1.1rem'}}>
                                ✅ {isArabic ? "الإجابة المثالية:" : "Ideal Answer:"}
                            </strong>
                            <p style={{fontSize: '1rem', lineHeight: '1.8', color: '#166534', margin: 0}}>
                                {results.content?.ideal_answer}
                            </p>
                        </div>

                    </div>
                </div>
            )}

          </div>
          <button className="btn-primary" onClick={() => { setStep(1); setActiveTab('vision'); }} style={{margin: '40px auto', display: 'block'}}>Start New Interview</button>
        </div>
      )}
    </div>
  );
}

export default App;