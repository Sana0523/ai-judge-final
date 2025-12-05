import { useState, useRef, useEffect } from 'react'
import { Upload, Mic, MicOff, Play, Square, Loader2, Trophy, X } from 'lucide-react'
import { CircularProgressbar, buildStyles } from 'react-circular-progressbar'
import 'react-circular-progressbar/dist/styles.css'
import axios from 'axios'
import { motion, AnimatePresence } from 'framer-motion'

const API_BASE_URL = 'http://localhost:8000'

function App() {
  const [mode, setMode] = useState('upload') // 'upload' or 'live'
  const [isRecording, setIsRecording] = useState(false)
  const [isProcessing, setIsProcessing] = useState(false)
  const [results, setResults] = useState(null)
  const [error, setError] = useState(null)
  const [liveTranscript, setLiveTranscript] = useState([])
  const [isDragOver, setIsDragOver] = useState(false)
  const [recordedAudioBlob, setRecordedAudioBlob] = useState(null)

  const mediaRecorderRef = useRef(null)
  const websocketRef = useRef(null)
  const fileInputRef = useRef(null)
  const isRecordingRef = useRef(false)
  const audioChunksRef = useRef([])
  const mediaRecorderForFileRef = useRef(null)

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (websocketRef.current) {
        websocketRef.current.close()
      }
      if (mediaRecorderRef.current) {
        const { stream, audioContext, processor, source } = mediaRecorderRef.current
        if (source) source.disconnect()
        if (processor) processor.disconnect()
        if (audioContext) {
          audioContext.close().catch(console.error)
        }
        if (stream) {
          stream.getTracks().forEach(track => track.stop())
        }
      }
    }
  }, [])

  const startLiveRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ 
        audio: {
          sampleRate: 16000,
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true
        }
      })

      // Also record to a blob for later analysis
      audioChunksRef.current = []
      const mediaRecorder = new MediaRecorder(stream, {
        mimeType: 'audio/webm;codecs=opus'
      })
      
      mediaRecorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data)
        }
      }
      
      mediaRecorder.onstop = () => {
        const audioBlob = new Blob(audioChunksRef.current, { type: 'audio/webm' })
        setRecordedAudioBlob(audioBlob)
      }
      
      mediaRecorder.start()
      mediaRecorderForFileRef.current = mediaRecorder

      // Connect to WebSocket
      const ws = new WebSocket(`ws://localhost:8000/ws/transcribe?speaker_id=speaker_1`)
      
      ws.onopen = () => {
        console.log('WebSocket connected')
        isRecordingRef.current = true
        setIsRecording(true)
        setLiveTranscript([])
        setError(null)
        setRecordedAudioBlob(null)
      }

      ws.onmessage = (event) => {
        const data = JSON.parse(event.data)
        if (data.type === 'partial' && data.data) {
          setLiveTranscript(prev => [...prev, data.data])
        }
      }

      ws.onerror = (err) => {
        console.error('WebSocket error:', err)
        isRecordingRef.current = false
        setError('WebSocket connection failed')
        setIsRecording(false)
      }

      ws.onclose = () => {
        console.log('WebSocket closed')
        isRecordingRef.current = false
        setIsRecording(false)
      }

      websocketRef.current = ws

      // Use Web Audio API to capture raw PCM audio for WebSocket
      const audioContext = new (window.AudioContext || window.webkitAudioContext)({
        sampleRate: 16000
      })
      const source = audioContext.createMediaStreamSource(stream)
      const processor = audioContext.createScriptProcessor(4096, 1, 1)

      processor.onaudioprocess = (e) => {
        if (ws.readyState === WebSocket.OPEN && isRecordingRef.current) {
          const inputData = e.inputBuffer.getChannelData(0)
          // Convert Float32 to Int16 PCM
          const pcmData = new Int16Array(inputData.length)
          for (let i = 0; i < inputData.length; i++) {
            const s = Math.max(-1, Math.min(1, inputData[i]))
            pcmData[i] = s < 0 ? s * 0x8000 : s * 0x7FFF
          }
          // Send as ArrayBuffer
          ws.send(pcmData.buffer)
        }
      }

      source.connect(processor)
      processor.connect(audioContext.destination)

      // Store references for cleanup
      mediaRecorderRef.current = {
        stream,
        audioContext,
        processor,
        source
      }
    } catch (err) {
      console.error('Error starting recording:', err)
      setError('Failed to access microphone. Please check permissions.')
    }
  }

  const stopLiveRecording = () => {
    isRecordingRef.current = false
    
    // Stop MediaRecorder to finalize the blob
    if (mediaRecorderForFileRef.current && mediaRecorderForFileRef.current.state !== 'inactive') {
      mediaRecorderForFileRef.current.stop()
    }
    
    if (mediaRecorderRef.current) {
      const { stream, audioContext, processor, source } = mediaRecorderRef.current
      
      // Disconnect audio nodes
      if (source) source.disconnect()
      if (processor) processor.disconnect()
      if (audioContext) {
        audioContext.close().catch(console.error)
      }
      
      // Stop all tracks
      if (stream) {
        stream.getTracks().forEach(track => track.stop())
      }
      
      mediaRecorderRef.current = null
    }
    
    if (websocketRef.current) {
      websocketRef.current.close()
      websocketRef.current = null
    }
    
    setIsRecording(false)
  }

  const analyzeLiveRecording = async () => {
    if (!recordedAudioBlob) {
      setError('No recording available to analyze')
      return
    }

    setIsProcessing(true)
    setError(null)
    setResults(null)

    try {
      // Convert WebM blob to WAV format for backend compatibility
      const formData = new FormData()
      formData.append('file', recordedAudioBlob, 'recording.webm')

      const response = await axios.post(`${API_BASE_URL}/transcribe/`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      })

      if (response.data.error) {
        setError(response.data.error)
      } else {
        console.log('Full response:', response.data)
        console.log('AI Judgement:', response.data.ai_judgement)
        console.log('AI Judgement keys:', response.data.ai_judgement ? Object.keys(response.data.ai_judgement) : 'none')
        if (response.data.ai_judgement?.judge_scores) {
          console.log('judge_scores array:', response.data.ai_judgement.judge_scores)
          console.log('judge_scores[0]:', response.data.ai_judgement.judge_scores[0])
          console.log('judge_scores[0] keys:', response.data.ai_judgement.judge_scores[0] ? Object.keys(response.data.ai_judgement.judge_scores[0]) : 'none')
          console.log('judge_scores[0] FULL:', JSON.stringify(response.data.ai_judgement.judge_scores[0], null, 2))
        }
        
        // Transform the data if it's in a different format
        if (response.data.ai_judgement) {
          // Handle judge_analysis array format: [{speaker, scores: {logic, evidence, delivery}, feedback: {logic, evidence, delivery}}]
          if (response.data.ai_judgement.judge_analysis && Array.isArray(response.data.ai_judgement.judge_analysis)) {
            console.log('Transforming from judge_analysis format...')
            const judgeAnalysis = response.data.ai_judgement.judge_analysis
            
            // Transform to expected format
            const scores = {}
            let maxTotal = -1
            let winner = null
            const feedbackSummary = {}
            
            judgeAnalysis.forEach((analysis, index) => {
              console.log(`Processing judge_analysis[${index}]:`, JSON.stringify(analysis, null, 2))
              const speakerId = analysis.speaker || analysis.speaker_name || 'UNKNOWN'
              
              // Extract scores from scores object
              const scoresObj = analysis.scores || {}
              const logic = Number(scoresObj.logic) || Number(scoresObj.logic_score) || Number(scoresObj.Logic_Coherence) || 0
              const evidence = Number(scoresObj.evidence) || Number(scoresObj.evidence_score) || Number(scoresObj.Evidence_Facts) || 0
              const delivery = Number(scoresObj.delivery) || Number(scoresObj.delivery_score) || Number(scoresObj.Delivery_Clarity) || 0
              const total = logic + evidence + delivery
              
              console.log(`Speaker ${speakerId}: logic=${logic}, evidence=${evidence}, delivery=${delivery}, total=${total}`)
              
              scores[speakerId] = {
                Logic_Coherence: logic,
                Evidence_Facts: evidence,
                Delivery_Clarity: delivery,
                Total_Score: total
              }
              
              // Track winner (highest total score)
              if (total > maxTotal) {
                maxTotal = total
                winner = speakerId
              }
              
              // Extract feedback
              if (analysis.feedback) {
                if (typeof analysis.feedback === 'string') {
                  feedbackSummary[speakerId] = analysis.feedback
                } else if (typeof analysis.feedback === 'object') {
                  // Category-based feedback
                  const feedbackParts = []
                  if (analysis.feedback.logic) {
                    feedbackParts.push(`Logic: ${analysis.feedback.logic}`)
                  }
                  if (analysis.feedback.evidence) {
                    feedbackParts.push(`Evidence: ${analysis.feedback.evidence}`)
                  }
                  if (analysis.feedback.delivery) {
                    feedbackParts.push(`Delivery: ${analysis.feedback.delivery}`)
                  }
                  feedbackSummary[speakerId] = feedbackParts.join('\n\n')
                }
              }
            })
            
            response.data.ai_judgement = {
              scores: scores,
              overall_winner: winner,
              feedback_summary: feedbackSummary
            }
            console.log('Transformed AI Judgement (judge_analysis format):', JSON.stringify(response.data.ai_judgement, null, 2))
          }
          // Handle speaker_scores array format (Gemini's actual response format)
          else if (response.data.ai_judgement.speaker_scores && Array.isArray(response.data.ai_judgement.speaker_scores)) {
            console.log('Transforming from speaker_scores format...')
            const speakerScores = response.data.ai_judgement.speaker_scores
            
            // Transform to expected format
            const scores = {}
            let maxTotal = -1
            let winner = null
            
            speakerScores.forEach(speakerData => {
              const speakerId = speakerData.speaker_name || speakerData.speaker || 'UNKNOWN'
              const logic = speakerData.logic_score || speakerData.Logic_Coherence || 0
              const evidence = speakerData.evidence_score || speakerData.Evidence_Facts || 0
              const delivery = speakerData.delivery_score || speakerData.Delivery_Clarity || 0
              const total = logic + evidence + delivery
              
              scores[speakerId] = {
                Logic_Coherence: logic,
                Evidence_Facts: evidence,
                Delivery_Clarity: delivery,
                Total_Score: total
              }
              
              // Track winner (highest total score)
              if (total > maxTotal) {
                maxTotal = total
                winner = speakerId
              }
            })
            
            response.data.ai_judgement = {
              scores: scores,
              overall_winner: winner,
              feedback_summary: response.data.ai_judgement.feedback_summary || response.data.ai_judgement.feedback || {}
            }
            console.log('Transformed AI Judgement:', JSON.stringify(response.data.ai_judgement, null, 2))
          }
          // Handle judge_scores array format (alternative format)
          else if (response.data.ai_judgement.judge_scores && Array.isArray(response.data.ai_judgement.judge_scores)) {
            const judgeData = response.data.ai_judgement.judge_scores[0]
            if (judgeData) {
              console.log('Transforming from judge_scores format...')
              console.log('judgeData full object:', JSON.stringify(judgeData, null, 2))
              
               // Check if this is the simple format: {speaker, logic, evidence, delivery, feedback}
               if (judgeData.speaker && (judgeData.logic !== undefined || judgeData.evidence !== undefined || judgeData.delivery !== undefined)) {
                 const speakerId = judgeData.speaker || 'UNKNOWN'
                 const logic = judgeData.logic || judgeData.logic_score || judgeData.Logic_Coherence || 0
                 const evidence = judgeData.evidence || judgeData.evidence_score || judgeData.Evidence_Facts || 0
                 const delivery = judgeData.delivery || judgeData.delivery_score || judgeData.Delivery_Clarity || 0
                 const total = logic + evidence + delivery
                 
                 // Extract feedback from judgeData or top level
                 let feedbackSummary = {}
                 if (judgeData.feedback) {
                   if (typeof judgeData.feedback === 'string' && judgeData.feedback.trim()) {
                     feedbackSummary[speakerId] = judgeData.feedback.trim()
                   } else if (typeof judgeData.feedback === 'object') {
                     // Category-based feedback
                     const feedbackParts = []
                     if (judgeData.feedback.logic && judgeData.feedback.logic.trim()) {
                       feedbackParts.push(`Logic: ${judgeData.feedback.logic.trim()}`)
                     }
                     if (judgeData.feedback.evidence && judgeData.feedback.evidence.trim()) {
                       feedbackParts.push(`Evidence: ${judgeData.feedback.evidence.trim()}`)
                     }
                     if (judgeData.feedback.delivery && judgeData.feedback.delivery.trim()) {
                       feedbackParts.push(`Delivery: ${judgeData.feedback.delivery.trim()}`)
                     }
                     if (feedbackParts.length > 0) {
                       feedbackSummary[speakerId] = feedbackParts.join('\n\n')
                     }
                   }
                 } else if (response.data.ai_judgement.feedback) {
                   if (typeof response.data.ai_judgement.feedback === 'string' && response.data.ai_judgement.feedback.trim()) {
                     feedbackSummary[speakerId] = response.data.ai_judgement.feedback.trim()
                   } else if (typeof response.data.ai_judgement.feedback === 'object') {
                     const feedbackParts = []
                     if (response.data.ai_judgement.feedback.logic && response.data.ai_judgement.feedback.logic.trim()) {
                       feedbackParts.push(`Logic: ${response.data.ai_judgement.feedback.logic.trim()}`)
                     }
                     if (response.data.ai_judgement.feedback.evidence && response.data.ai_judgement.feedback.evidence.trim()) {
                       feedbackParts.push(`Evidence: ${response.data.ai_judgement.feedback.evidence.trim()}`)
                     }
                     if (response.data.ai_judgement.feedback.delivery && response.data.ai_judgement.feedback.delivery.trim()) {
                       feedbackParts.push(`Delivery: ${response.data.ai_judgement.feedback.delivery.trim()}`)
                     }
                     if (feedbackParts.length > 0) {
                       feedbackSummary[speakerId] = feedbackParts.join('\n\n')
                     }
                   }
                 } else if (response.data.ai_judgement.feedback_summary && 
                            typeof response.data.ai_judgement.feedback_summary === 'object') {
                   // Only use feedback_summary if it has non-empty values
                   const validFeedback = {}
                   for (const [key, value] of Object.entries(response.data.ai_judgement.feedback_summary)) {
                     if (value && typeof value === 'string' && value.trim()) {
                       validFeedback[key] = value.trim()
                     } else if (value && typeof value === 'object') {
                       validFeedback[key] = value
                     }
                   }
                   if (Object.keys(validFeedback).length > 0) {
                     feedbackSummary = validFeedback
                   }
                 }
                 
                 response.data.ai_judgement = {
                   scores: {
                     [speakerId]: {
                       Logic_Coherence: logic,
                       Evidence_Facts: evidence,
                       Delivery_Clarity: delivery,
                       Total_Score: total
                     }
                   },
                   overall_winner: speakerId,
                   feedback_summary: feedbackSummary
                 }
                 console.log('Transformed AI Judgement (simple format):', JSON.stringify(response.data.ai_judgement, null, 2))
               }
              // Check if scores object already has the wrong structure (speaker, logic, evidence, delivery as keys)
              else if (judgeData.scores && typeof judgeData.scores === 'object' && judgeData.scores.speaker) {
                // This means scores is {speaker: "UNKNOWN", logic: 2, evidence: 1, delivery: 3}
                const speakerId = judgeData.scores.speaker || 'UNKNOWN'
                const logic = judgeData.scores.logic || 0
                const evidence = judgeData.scores.evidence || 0
                const delivery = judgeData.scores.delivery || 0
                const total = logic + evidence + delivery
                
                response.data.ai_judgement = {
                  scores: {
                    [speakerId]: {
                      Logic_Coherence: logic,
                      Evidence_Facts: evidence,
                      Delivery_Clarity: delivery,
                      Total_Score: total
                    }
                  },
                  overall_winner: speakerId,
                  feedback_summary: response.data.ai_judgement.feedback_summary || response.data.ai_judgement.feedback || {}
                }
                console.log('Transformed AI Judgement (nested scores format):', JSON.stringify(response.data.ai_judgement, null, 2))
              }
              // Handle other formats
              else {
                // Helper function to find nested object with speaker-like keys
                const findScoresObject = (obj) => {
                  if (!obj || typeof obj !== 'object') return null
                  const keys = Object.keys(obj)
                  // Check if this object has speaker-like keys
                  const hasSpeakerKeys = keys.some(k => 
                    k.toUpperCase().includes('SPEAKER') || 
                    k.includes('_00') || k.includes('_01') ||
                    (typeof obj[k] === 'object' && obj[k] !== null && 
                     (obj[k].Logic_Coherence !== undefined || obj[k].Evidence_Facts !== undefined))
                  )
                  if (hasSpeakerKeys) return obj
                  
                  // Recursively search nested objects
                  for (const key of keys) {
                    if (typeof obj[key] === 'object' && obj[key] !== null) {
                      const found = findScoresObject(obj[key])
                      if (found) return found
                    }
                  }
                  return null
                }
                
                // Try to extract scores, winner, and feedback from various possible locations
                let scores = judgeData.scores || judgeData.score || judgeData.speaker_scores
                let overall_winner = judgeData.overall_winner || judgeData.winner || judgeData.winning_speaker
                let feedback_summary = judgeData.feedback_summary || judgeData.feedback || judgeData.critique
                
                // If no scores found, search recursively
                if (!scores) {
                  scores = findScoresObject(judgeData)
                }
                
                // If still no scores, maybe judgeData itself has speaker keys at top level
                if (!scores && typeof judgeData === 'object') {
                  const keys = Object.keys(judgeData)
                  const speakerKeys = keys.filter(k => 
                    k.toUpperCase().includes('SPEAKER') || 
                    (typeof judgeData[k] === 'object' && judgeData[k] && 
                     (judgeData[k].Logic_Coherence !== undefined || judgeData[k].Total_Score !== undefined))
                  )
                  if (speakerKeys.length > 0) {
                    // Build scores object from speaker keys
                    scores = {}
                    speakerKeys.forEach(key => {
                      scores[key] = judgeData[key]
                    })
                  }
                }
                
                // Transform to expected format
                response.data.ai_judgement = {
                  scores: scores || {},
                  overall_winner: overall_winner || null,
                  feedback_summary: feedback_summary || {}
                }
                console.log('Transformed AI Judgement:', JSON.stringify(response.data.ai_judgement, null, 2))
              }
            }
          }
           // Handle category-based format: {scores: {logic, evidence, delivery}, feedback_summary: {logic, evidence, delivery}}
           else if (response.data.ai_judgement.scores && 
                    typeof response.data.ai_judgement.scores === 'object' &&
                    !Array.isArray(response.data.ai_judgement.scores) &&
                    (response.data.ai_judgement.scores.logic !== undefined || 
                     response.data.ai_judgement.scores.evidence !== undefined || 
                     response.data.ai_judgement.scores.delivery !== undefined) &&
                    !Object.keys(response.data.ai_judgement.scores).some(k => k.toUpperCase().includes('SPEAKER'))) {
             console.log('Transforming from category-based format...')
             const speakerId = response.data.speaker || response.data.ai_judgement.speaker || 'UNKNOWN'
             const scoresObj = response.data.ai_judgement.scores
             const logic = Number(scoresObj.logic) || 0
             const evidence = Number(scoresObj.evidence) || 0
             const delivery = Number(scoresObj.delivery) || 0
             const total = logic + evidence + delivery
             
             response.data.ai_judgement.scores = {
               [speakerId]: {
                 Logic_Coherence: logic,
                 Evidence_Facts: evidence,
                 Delivery_Clarity: delivery,
                 Total_Score: total
               }
             }
             
             // Transform feedback_summary if it's category-based
             if (response.data.ai_judgement.feedback_summary && 
                 typeof response.data.ai_judgement.feedback_summary === 'object' &&
                 (response.data.ai_judgement.feedback_summary.logic || 
                  response.data.ai_judgement.feedback_summary.evidence || 
                  response.data.ai_judgement.feedback_summary.delivery)) {
               const feedbackParts = []
               if (response.data.ai_judgement.feedback_summary.logic) {
                 feedbackParts.push(`Logic: ${response.data.ai_judgement.feedback_summary.logic}`)
               }
               if (response.data.ai_judgement.feedback_summary.evidence) {
                 feedbackParts.push(`Evidence: ${response.data.ai_judgement.feedback_summary.evidence}`)
               }
               if (response.data.ai_judgement.feedback_summary.delivery) {
                 feedbackParts.push(`Delivery: ${response.data.ai_judgement.feedback_summary.delivery}`)
               }
               response.data.ai_judgement.feedback_summary = {
                 [speakerId]: feedbackParts.join('\n\n')
               }
             }
             
             if (!response.data.ai_judgement.overall_winner) {
               response.data.ai_judgement.overall_winner = speakerId
             }
             console.log('Transformed AI Judgement (category-based format):', JSON.stringify(response.data.ai_judgement, null, 2))
           }
           // Handle flat format: {speaker_name, logic_score, evidence_score, delivery_score, feedback: {logic, evidence, delivery}}
           else if (response.data.ai_judgement.speaker_name && 
                    (response.data.ai_judgement.logic_score !== undefined || 
                     response.data.ai_judgement.evidence_score !== undefined || 
                     response.data.ai_judgement.delivery_score !== undefined)) {
             console.log('Transforming from flat format (speaker_name, *_score, feedback)...')
             const speakerId = response.data.ai_judgement.speaker_name || 'UNKNOWN'
             const logic = Number(response.data.ai_judgement.logic_score) || 0
             const evidence = Number(response.data.ai_judgement.evidence_score) || 0
             const delivery = Number(response.data.ai_judgement.delivery_score) || 0
             const total = logic + evidence + delivery
             
             // Handle feedback - could be object with logic/evidence/delivery keys, or a string
             let feedbackSummary = {}
             if (response.data.ai_judgement.feedback) {
               if (typeof response.data.ai_judgement.feedback === 'string') {
                 feedbackSummary[speakerId] = response.data.ai_judgement.feedback
               } else if (typeof response.data.ai_judgement.feedback === 'object') {
                 // Category-based feedback
                 const feedbackParts = []
                 if (response.data.ai_judgement.feedback.logic) {
                   feedbackParts.push(`Logic: ${response.data.ai_judgement.feedback.logic}`)
                 }
                 if (response.data.ai_judgement.feedback.evidence) {
                   feedbackParts.push(`Evidence: ${response.data.ai_judgement.feedback.evidence}`)
                 }
                 if (response.data.ai_judgement.feedback.delivery) {
                   feedbackParts.push(`Delivery: ${response.data.ai_judgement.feedback.delivery}`)
                 }
                 feedbackSummary[speakerId] = feedbackParts.join('\n\n')
               }
             }
             
             response.data.ai_judgement = {
               scores: {
                 [speakerId]: {
                   Logic_Coherence: logic,
                   Evidence_Facts: evidence,
                   Delivery_Clarity: delivery,
                   Total_Score: total
                 }
               },
               overall_winner: speakerId,
               feedback_summary: feedbackSummary
             }
             console.log('Transformed AI Judgement (flat format):', JSON.stringify(response.data.ai_judgement, null, 2))
           }
           // Handle flat format FIRST: {speaker_name, logic_score, evidence_score, delivery_score, feedback: {logic, evidence, delivery}}
           else if (response.data.ai_judgement.speaker_name && 
                    (response.data.ai_judgement.logic_score !== undefined || 
                     response.data.ai_judgement.evidence_score !== undefined || 
                     response.data.ai_judgement.delivery_score !== undefined)) {
             console.log('Transforming from flat format (speaker_name, *_score, feedback)...')
             const speakerId = response.data.ai_judgement.speaker_name || 'UNKNOWN'
             const logic = Number(response.data.ai_judgement.logic_score) || 0
             const evidence = Number(response.data.ai_judgement.evidence_score) || 0
             const delivery = Number(response.data.ai_judgement.delivery_score) || 0
             const total = logic + evidence + delivery
             
             // Handle feedback - could be object with logic/evidence/delivery keys, or a string
             let feedbackSummary = {}
             if (response.data.ai_judgement.feedback) {
               if (typeof response.data.ai_judgement.feedback === 'string') {
                 feedbackSummary[speakerId] = response.data.ai_judgement.feedback
               } else if (typeof response.data.ai_judgement.feedback === 'object') {
                 // Category-based feedback
                 const feedbackParts = []
                 if (response.data.ai_judgement.feedback.logic) {
                   feedbackParts.push(`Logic: ${response.data.ai_judgement.feedback.logic}`)
                 }
                 if (response.data.ai_judgement.feedback.evidence) {
                   feedbackParts.push(`Evidence: ${response.data.ai_judgement.feedback.evidence}`)
                 }
                 if (response.data.ai_judgement.feedback.delivery) {
                   feedbackParts.push(`Delivery: ${response.data.ai_judgement.feedback.delivery}`)
                 }
                 feedbackSummary[speakerId] = feedbackParts.join('\n\n')
               }
             }
             
             response.data.ai_judgement = {
               scores: {
                 [speakerId]: {
                   Logic_Coherence: logic,
                   Evidence_Facts: evidence,
                   Delivery_Clarity: delivery,
                   Total_Score: total
                 }
               },
               overall_winner: speakerId,
               feedback_summary: feedbackSummary
             }
             console.log('Transformed AI Judgement (flat format):', JSON.stringify(response.data.ai_judgement, null, 2))
           }
           // If it's already in the correct format, keep it
           else if (response.data.ai_judgement.scores && response.data.ai_judgement.overall_winner) {
             console.log('AI Judgement already in correct format')
           }
          // Handle top-level format: {speaker, scores: {logic, evidence, delivery}, feedback}
          else if (response.data.ai_judgement.speaker && response.data.ai_judgement.scores && 
                   (response.data.ai_judgement.scores.logic !== undefined || 
                    response.data.ai_judgement.scores.evidence !== undefined || 
                    response.data.ai_judgement.scores.delivery !== undefined)) {
            console.log('Transforming from top-level format (speaker, scores, feedback)...')
            const speakerId = response.data.ai_judgement.speaker || 'UNKNOWN'
            const scoresObj = response.data.ai_judgement.scores
            const logic = Number(scoresObj.logic) || Number(scoresObj.logic_score) || Number(scoresObj.Logic_Coherence) || 0
            const evidence = Number(scoresObj.evidence) || Number(scoresObj.evidence_score) || Number(scoresObj.Evidence_Facts) || 0
            const delivery = Number(scoresObj.delivery) || Number(scoresObj.delivery_score) || Number(scoresObj.Delivery_Clarity) || 0
            const total = logic + evidence + delivery
            
            const feedback = response.data.ai_judgement.feedback || response.data.ai_judgement.feedback_summary || ''
            
            response.data.ai_judgement = {
              scores: {
                [speakerId]: {
                  Logic_Coherence: logic,
                  Evidence_Facts: evidence,
                  Delivery_Clarity: delivery,
                  Total_Score: total
                }
              },
              overall_winner: speakerId,
              feedback_summary: feedback ? { [speakerId]: feedback } : {}
            }
            console.log('Transformed AI Judgement (top-level format):', JSON.stringify(response.data.ai_judgement, null, 2))
          }
          // Handle flat format: {speaker_name, logic_score, evidence_score, delivery_score, feedback: {logic, evidence, delivery}}
          else if (response.data.ai_judgement.speaker_name && 
                   (response.data.ai_judgement.logic_score !== undefined || 
                    response.data.ai_judgement.evidence_score !== undefined || 
                    response.data.ai_judgement.delivery_score !== undefined)) {
            console.log('Transforming from flat format (speaker_name, *_score, feedback)...')
            const speakerId = response.data.ai_judgement.speaker_name || 'UNKNOWN'
            const logic = Number(response.data.ai_judgement.logic_score) || 0
            const evidence = Number(response.data.ai_judgement.evidence_score) || 0
            const delivery = Number(response.data.ai_judgement.delivery_score) || 0
            const total = logic + evidence + delivery
            
            // Handle feedback - could be object with logic/evidence/delivery keys, or a string
            let feedbackSummary = {}
            if (response.data.ai_judgement.feedback) {
              if (typeof response.data.ai_judgement.feedback === 'string') {
                feedbackSummary[speakerId] = response.data.ai_judgement.feedback
              } else if (typeof response.data.ai_judgement.feedback === 'object') {
                // Category-based feedback
                const feedbackParts = []
                if (response.data.ai_judgement.feedback.logic) {
                  feedbackParts.push(`Logic: ${response.data.ai_judgement.feedback.logic}`)
                }
                if (response.data.ai_judgement.feedback.evidence) {
                  feedbackParts.push(`Evidence: ${response.data.ai_judgement.feedback.evidence}`)
                }
                if (response.data.ai_judgement.feedback.delivery) {
                  feedbackParts.push(`Delivery: ${response.data.ai_judgement.feedback.delivery}`)
                }
                feedbackSummary[speakerId] = feedbackParts.join('\n\n')
              }
            }
            
            response.data.ai_judgement = {
              scores: {
                [speakerId]: {
                  Logic_Coherence: logic,
                  Evidence_Facts: evidence,
                  Delivery_Clarity: delivery,
                  Total_Score: total
                }
              },
              overall_winner: speakerId,
              feedback_summary: feedbackSummary
            }
            console.log('Transformed AI Judgement (flat format):', JSON.stringify(response.data.ai_judgement, null, 2))
          }
          // If structure is completely different, log it for debugging
          else {
            console.warn('AI Judgement has unexpected structure:', response.data.ai_judgement)
          }
        }
        
         // Final check: if scores object has wrong structure, fix it
         if (response.data.ai_judgement && response.data.ai_judgement.scores) {
           const scores = response.data.ai_judgement.scores
           
           // Check if scores has category-based structure: {logic, evidence, delivery} (no speaker keys)
           if (!scores.speaker && (scores.logic !== undefined || scores.evidence !== undefined || scores.delivery !== undefined)) {
             // Check if it's category-based (logic, evidence, delivery as keys) vs speaker-based
             const hasCategoryKeys = scores.logic !== undefined || scores.evidence !== undefined || scores.delivery !== undefined
             const hasSpeakerKeys = Object.keys(scores).some(k => k.toUpperCase().includes('SPEAKER') || k.includes('_00') || k.includes('_01'))
             
             if (hasCategoryKeys && !hasSpeakerKeys) {
               console.log('Fixing category-based scores structure...')
               // This is category-based format, need to convert to speaker-based
               const speakerId = response.data.ai_judgement.speaker || 'UNKNOWN'
               const logic = Number(scores.logic) || 0
               const evidence = Number(scores.evidence) || 0
               const delivery = Number(scores.delivery) || 0
               const total = logic + evidence + delivery
               
               response.data.ai_judgement.scores = {
                 [speakerId]: {
                   Logic_Coherence: logic,
                   Evidence_Facts: evidence,
                   Delivery_Clarity: delivery,
                   Total_Score: total
                 }
               }
               
               // Also transform feedback_summary if it's category-based
               if (response.data.ai_judgement.feedback_summary && 
                   typeof response.data.ai_judgement.feedback_summary === 'object' &&
                   (response.data.ai_judgement.feedback_summary.logic || 
                    response.data.ai_judgement.feedback_summary.evidence || 
                    response.data.ai_judgement.feedback_summary.delivery)) {
                 // Combine category feedbacks into a single feedback string
                 const feedbackParts = []
                 if (response.data.ai_judgement.feedback_summary.logic) {
                   feedbackParts.push(`Logic: ${response.data.ai_judgement.feedback_summary.logic}`)
                 }
                 if (response.data.ai_judgement.feedback_summary.evidence) {
                   feedbackParts.push(`Evidence: ${response.data.ai_judgement.feedback_summary.evidence}`)
                 }
                 if (response.data.ai_judgement.feedback_summary.delivery) {
                   feedbackParts.push(`Delivery: ${response.data.ai_judgement.feedback_summary.delivery}`)
                 }
                 response.data.ai_judgement.feedback_summary = {
                   [speakerId]: feedbackParts.join('\n\n')
                 }
               }
               
               if (!response.data.ai_judgement.overall_winner) {
                 response.data.ai_judgement.overall_winner = speakerId
               }
               console.log('Fixed category-based scores structure:', JSON.stringify(response.data.ai_judgement, null, 2))
             }
           }
           // Check if scores has the wrong structure (flat object with speaker, logic, evidence, delivery)
           else if (scores.speaker && (scores.logic !== undefined || scores.evidence !== undefined || scores.delivery !== undefined)) {
             console.log('Fixing incorrectly structured scores object...')
             const speakerId = scores.speaker || 'UNKNOWN'
             const logic = Number(scores.logic) || 0
             const evidence = Number(scores.evidence) || 0
             const delivery = Number(scores.delivery) || 0
             const total = logic + evidence + delivery
             
             response.data.ai_judgement.scores = {
               [speakerId]: {
                 Logic_Coherence: logic,
                 Evidence_Facts: evidence,
                 Delivery_Clarity: delivery,
                 Total_Score: total
               }
             }
             if (!response.data.ai_judgement.overall_winner) {
               response.data.ai_judgement.overall_winner = speakerId
             }
             console.log('Fixed scores structure:', JSON.stringify(response.data.ai_judgement, null, 2))
           }
         }
        
        // Check if ai_judgement has an error before setting results
        if (response.data.ai_judgement && response.data.ai_judgement.error) {
          setError(`AI Judgement Error: ${response.data.ai_judgement.error}`)
          // Still set results so user can see transcript, but scores will show as 0
        }
        
        // Check if response has a top-level error (pipeline error)
        if (response.data.error) {
          setError(`Pipeline Error: ${response.data.error}`)
          // Still set results if available
        }
        
        setResults(response.data)
      }
    } catch (err) {
      setError(err.response?.data?.error || err.message || 'Failed to analyze recording')
    } finally {
      setIsProcessing(false)
    }
  }

  const handleFileUpload = async (file) => {
    if (!file) return

    setIsProcessing(true)
    setError(null)
    setResults(null)

    const formData = new FormData()
    formData.append('file', file)

    try {
      const response = await axios.post(`${API_BASE_URL}/transcribe/`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      })

      if (response.data.error) {
        setError(response.data.error)
      } else {
        console.log('Full response:', response.data)
        console.log('AI Judgement:', response.data.ai_judgement)
        console.log('AI Judgement keys:', response.data.ai_judgement ? Object.keys(response.data.ai_judgement) : 'none')
        if (response.data.ai_judgement?.judge_scores) {
          console.log('judge_scores array:', response.data.ai_judgement.judge_scores)
          console.log('judge_scores[0]:', response.data.ai_judgement.judge_scores[0])
          console.log('judge_scores[0] keys:', response.data.ai_judgement.judge_scores[0] ? Object.keys(response.data.ai_judgement.judge_scores[0]) : 'none')
          console.log('judge_scores[0] FULL:', JSON.stringify(response.data.ai_judgement.judge_scores[0], null, 2))
        }
        
        // Transform the data if it's in a different format
        if (response.data.ai_judgement) {
          // Handle judge_analysis array format: [{speaker, scores: {logic, evidence, delivery}, feedback: {logic, evidence, delivery}}]
          if (response.data.ai_judgement.judge_analysis && Array.isArray(response.data.ai_judgement.judge_analysis)) {
            console.log('Transforming from judge_analysis format...')
            const judgeAnalysis = response.data.ai_judgement.judge_analysis
            
            // Transform to expected format
            const scores = {}
            let maxTotal = -1
            let winner = null
            const feedbackSummary = {}
            
            judgeAnalysis.forEach((analysis, index) => {
              console.log(`Processing judge_analysis[${index}]:`, JSON.stringify(analysis, null, 2))
              const speakerId = analysis.speaker || analysis.speaker_name || 'UNKNOWN'
              
              // Extract scores from scores object
              const scoresObj = analysis.scores || {}
              const logic = Number(scoresObj.logic) || Number(scoresObj.logic_score) || Number(scoresObj.Logic_Coherence) || 0
              const evidence = Number(scoresObj.evidence) || Number(scoresObj.evidence_score) || Number(scoresObj.Evidence_Facts) || 0
              const delivery = Number(scoresObj.delivery) || Number(scoresObj.delivery_score) || Number(scoresObj.Delivery_Clarity) || 0
              const total = logic + evidence + delivery
              
              console.log(`Speaker ${speakerId}: logic=${logic}, evidence=${evidence}, delivery=${delivery}, total=${total}`)
              
              scores[speakerId] = {
                Logic_Coherence: logic,
                Evidence_Facts: evidence,
                Delivery_Clarity: delivery,
                Total_Score: total
              }
              
              // Track winner (highest total score)
              if (total > maxTotal) {
                maxTotal = total
                winner = speakerId
              }
              
              // Extract feedback
              if (analysis.feedback) {
                if (typeof analysis.feedback === 'string') {
                  feedbackSummary[speakerId] = analysis.feedback
                } else if (typeof analysis.feedback === 'object') {
                  // Category-based feedback
                  const feedbackParts = []
                  if (analysis.feedback.logic) {
                    feedbackParts.push(`Logic: ${analysis.feedback.logic}`)
                  }
                  if (analysis.feedback.evidence) {
                    feedbackParts.push(`Evidence: ${analysis.feedback.evidence}`)
                  }
                  if (analysis.feedback.delivery) {
                    feedbackParts.push(`Delivery: ${analysis.feedback.delivery}`)
                  }
                  feedbackSummary[speakerId] = feedbackParts.join('\n\n')
                }
              }
            })
            
            response.data.ai_judgement = {
              scores: scores,
              overall_winner: winner,
              feedback_summary: feedbackSummary
            }
            console.log('Transformed AI Judgement (judge_analysis format):', JSON.stringify(response.data.ai_judgement, null, 2))
          }
          // Handle speaker_scores array format (Gemini's actual response format)
          else if (response.data.ai_judgement.speaker_scores && Array.isArray(response.data.ai_judgement.speaker_scores)) {
            console.log('Transforming from speaker_scores format...')
            const speakerScores = response.data.ai_judgement.speaker_scores
            
            // Transform to expected format
            const scores = {}
            let maxTotal = -1
            let winner = null
            
            speakerScores.forEach(speakerData => {
              const speakerId = speakerData.speaker_name || speakerData.speaker || 'UNKNOWN'
              const logic = speakerData.logic_score || speakerData.Logic_Coherence || 0
              const evidence = speakerData.evidence_score || speakerData.Evidence_Facts || 0
              const delivery = speakerData.delivery_score || speakerData.Delivery_Clarity || 0
              const total = logic + evidence + delivery
              
              scores[speakerId] = {
                Logic_Coherence: logic,
                Evidence_Facts: evidence,
                Delivery_Clarity: delivery,
                Total_Score: total
              }
              
              // Track winner (highest total score)
              if (total > maxTotal) {
                maxTotal = total
                winner = speakerId
              }
            })
            
            response.data.ai_judgement = {
              scores: scores,
              overall_winner: winner,
              feedback_summary: response.data.ai_judgement.feedback_summary || response.data.ai_judgement.feedback || {}
            }
            console.log('Transformed AI Judgement:', JSON.stringify(response.data.ai_judgement, null, 2))
          }
          // Handle judge_scores array format (alternative format)
          else if (response.data.ai_judgement.judge_scores && Array.isArray(response.data.ai_judgement.judge_scores)) {
            const judgeData = response.data.ai_judgement.judge_scores[0]
            if (judgeData) {
              console.log('Transforming from judge_scores format...')
              console.log('judgeData full object:', JSON.stringify(judgeData, null, 2))
              
               // Check if this is the simple format: {speaker, logic, evidence, delivery, feedback}
               if (judgeData.speaker && (judgeData.logic !== undefined || judgeData.evidence !== undefined || judgeData.delivery !== undefined)) {
                 const speakerId = judgeData.speaker || 'UNKNOWN'
                 const logic = judgeData.logic || judgeData.logic_score || judgeData.Logic_Coherence || 0
                 const evidence = judgeData.evidence || judgeData.evidence_score || judgeData.Evidence_Facts || 0
                 const delivery = judgeData.delivery || judgeData.delivery_score || judgeData.Delivery_Clarity || 0
                 const total = logic + evidence + delivery
                 
                 // Extract feedback from judgeData or top level
                 let feedbackSummary = {}
                 if (judgeData.feedback) {
                   if (typeof judgeData.feedback === 'string' && judgeData.feedback.trim()) {
                     feedbackSummary[speakerId] = judgeData.feedback.trim()
                   } else if (typeof judgeData.feedback === 'object') {
                     // Category-based feedback
                     const feedbackParts = []
                     if (judgeData.feedback.logic && judgeData.feedback.logic.trim()) {
                       feedbackParts.push(`Logic: ${judgeData.feedback.logic.trim()}`)
                     }
                     if (judgeData.feedback.evidence && judgeData.feedback.evidence.trim()) {
                       feedbackParts.push(`Evidence: ${judgeData.feedback.evidence.trim()}`)
                     }
                     if (judgeData.feedback.delivery && judgeData.feedback.delivery.trim()) {
                       feedbackParts.push(`Delivery: ${judgeData.feedback.delivery.trim()}`)
                     }
                     if (feedbackParts.length > 0) {
                       feedbackSummary[speakerId] = feedbackParts.join('\n\n')
                     }
                   }
                 } else if (response.data.ai_judgement.feedback) {
                   if (typeof response.data.ai_judgement.feedback === 'string' && response.data.ai_judgement.feedback.trim()) {
                     feedbackSummary[speakerId] = response.data.ai_judgement.feedback.trim()
                   } else if (typeof response.data.ai_judgement.feedback === 'object') {
                     const feedbackParts = []
                     if (response.data.ai_judgement.feedback.logic && response.data.ai_judgement.feedback.logic.trim()) {
                       feedbackParts.push(`Logic: ${response.data.ai_judgement.feedback.logic.trim()}`)
                     }
                     if (response.data.ai_judgement.feedback.evidence && response.data.ai_judgement.feedback.evidence.trim()) {
                       feedbackParts.push(`Evidence: ${response.data.ai_judgement.feedback.evidence.trim()}`)
                     }
                     if (response.data.ai_judgement.feedback.delivery && response.data.ai_judgement.feedback.delivery.trim()) {
                       feedbackParts.push(`Delivery: ${response.data.ai_judgement.feedback.delivery.trim()}`)
                     }
                     if (feedbackParts.length > 0) {
                       feedbackSummary[speakerId] = feedbackParts.join('\n\n')
                     }
                   }
                 } else if (response.data.ai_judgement.feedback_summary && 
                            typeof response.data.ai_judgement.feedback_summary === 'object') {
                   // Only use feedback_summary if it has non-empty values
                   const validFeedback = {}
                   for (const [key, value] of Object.entries(response.data.ai_judgement.feedback_summary)) {
                     if (value && typeof value === 'string' && value.trim()) {
                       validFeedback[key] = value.trim()
                     } else if (value && typeof value === 'object') {
                       validFeedback[key] = value
                     }
                   }
                   if (Object.keys(validFeedback).length > 0) {
                     feedbackSummary = validFeedback
                   }
                 }
                 
                 response.data.ai_judgement = {
                   scores: {
                     [speakerId]: {
                       Logic_Coherence: logic,
                       Evidence_Facts: evidence,
                       Delivery_Clarity: delivery,
                       Total_Score: total
                     }
                   },
                   overall_winner: speakerId,
                   feedback_summary: feedbackSummary
                 }
                 console.log('Transformed AI Judgement (simple format):', JSON.stringify(response.data.ai_judgement, null, 2))
               }
              // Check if scores object already has the wrong structure (speaker, logic, evidence, delivery as keys)
              else if (judgeData.scores && typeof judgeData.scores === 'object' && judgeData.scores.speaker) {
                // This means scores is {speaker: "UNKNOWN", logic: 2, evidence: 1, delivery: 3}
                const speakerId = judgeData.scores.speaker || 'UNKNOWN'
                const logic = judgeData.scores.logic || 0
                const evidence = judgeData.scores.evidence || 0
                const delivery = judgeData.scores.delivery || 0
                const total = logic + evidence + delivery
                
                response.data.ai_judgement = {
                  scores: {
                    [speakerId]: {
                      Logic_Coherence: logic,
                      Evidence_Facts: evidence,
                      Delivery_Clarity: delivery,
                      Total_Score: total
                    }
                  },
                  overall_winner: speakerId,
                  feedback_summary: response.data.ai_judgement.feedback_summary || response.data.ai_judgement.feedback || {}
                }
                console.log('Transformed AI Judgement (nested scores format):', JSON.stringify(response.data.ai_judgement, null, 2))
              }
              // Handle other formats
              else {
                // Helper function to find nested object with speaker-like keys
                const findScoresObject = (obj) => {
                  if (!obj || typeof obj !== 'object') return null
                  const keys = Object.keys(obj)
                  // Check if this object has speaker-like keys
                  const hasSpeakerKeys = keys.some(k => 
                    k.toUpperCase().includes('SPEAKER') || 
                    k.includes('_00') || k.includes('_01') ||
                    (typeof obj[k] === 'object' && obj[k] !== null && 
                     (obj[k].Logic_Coherence !== undefined || obj[k].Evidence_Facts !== undefined))
                  )
                  if (hasSpeakerKeys) return obj
                  
                  // Recursively search nested objects
                  for (const key of keys) {
                    if (typeof obj[key] === 'object' && obj[key] !== null) {
                      const found = findScoresObject(obj[key])
                      if (found) return found
                    }
                  }
                  return null
                }
                
                // Try to extract scores, winner, and feedback from various possible locations
                let scores = judgeData.scores || judgeData.score || judgeData.speaker_scores
                let overall_winner = judgeData.overall_winner || judgeData.winner || judgeData.winning_speaker
                let feedback_summary = judgeData.feedback_summary || judgeData.feedback || judgeData.critique
                
                // If no scores found, search recursively
                if (!scores) {
                  scores = findScoresObject(judgeData)
                }
                
                // If still no scores, maybe judgeData itself has speaker keys at top level
                if (!scores && typeof judgeData === 'object') {
                  const keys = Object.keys(judgeData)
                  const speakerKeys = keys.filter(k => 
                    k.toUpperCase().includes('SPEAKER') || 
                    (typeof judgeData[k] === 'object' && judgeData[k] && 
                     (judgeData[k].Logic_Coherence !== undefined || judgeData[k].Total_Score !== undefined))
                  )
                  if (speakerKeys.length > 0) {
                    // Build scores object from speaker keys
                    scores = {}
                    speakerKeys.forEach(key => {
                      scores[key] = judgeData[key]
                    })
                  }
                }
                
                // Transform to expected format
                response.data.ai_judgement = {
                  scores: scores || {},
                  overall_winner: overall_winner || null,
                  feedback_summary: feedback_summary || {}
                }
                console.log('Transformed AI Judgement:', JSON.stringify(response.data.ai_judgement, null, 2))
              }
            }
          }
           // Handle category-based format: {scores: {logic, evidence, delivery}, feedback_summary: {logic, evidence, delivery}}
           else if (response.data.ai_judgement.scores && 
                    typeof response.data.ai_judgement.scores === 'object' &&
                    !Array.isArray(response.data.ai_judgement.scores) &&
                    (response.data.ai_judgement.scores.logic !== undefined || 
                     response.data.ai_judgement.scores.evidence !== undefined || 
                     response.data.ai_judgement.scores.delivery !== undefined) &&
                    !Object.keys(response.data.ai_judgement.scores).some(k => k.toUpperCase().includes('SPEAKER'))) {
             console.log('Transforming from category-based format...')
             const speakerId = response.data.speaker || response.data.ai_judgement.speaker || 'UNKNOWN'
             const scoresObj = response.data.ai_judgement.scores
             const logic = Number(scoresObj.logic) || 0
             const evidence = Number(scoresObj.evidence) || 0
             const delivery = Number(scoresObj.delivery) || 0
             const total = logic + evidence + delivery
             
             response.data.ai_judgement.scores = {
               [speakerId]: {
                 Logic_Coherence: logic,
                 Evidence_Facts: evidence,
                 Delivery_Clarity: delivery,
                 Total_Score: total
               }
             }
             
             // Transform feedback_summary if it's category-based
             if (response.data.ai_judgement.feedback_summary && 
                 typeof response.data.ai_judgement.feedback_summary === 'object' &&
                 (response.data.ai_judgement.feedback_summary.logic || 
                  response.data.ai_judgement.feedback_summary.evidence || 
                  response.data.ai_judgement.feedback_summary.delivery)) {
               const feedbackParts = []
               if (response.data.ai_judgement.feedback_summary.logic) {
                 feedbackParts.push(`Logic: ${response.data.ai_judgement.feedback_summary.logic}`)
               }
               if (response.data.ai_judgement.feedback_summary.evidence) {
                 feedbackParts.push(`Evidence: ${response.data.ai_judgement.feedback_summary.evidence}`)
               }
               if (response.data.ai_judgement.feedback_summary.delivery) {
                 feedbackParts.push(`Delivery: ${response.data.ai_judgement.feedback_summary.delivery}`)
               }
               response.data.ai_judgement.feedback_summary = {
                 [speakerId]: feedbackParts.join('\n\n')
               }
             }
             
             if (!response.data.ai_judgement.overall_winner) {
               response.data.ai_judgement.overall_winner = speakerId
             }
             console.log('Transformed AI Judgement (category-based format):', JSON.stringify(response.data.ai_judgement, null, 2))
           }
           // Handle flat format: {speaker_name, logic_score, evidence_score, delivery_score, feedback: {logic, evidence, delivery}}
           else if (response.data.ai_judgement.speaker_name && 
                    (response.data.ai_judgement.logic_score !== undefined || 
                     response.data.ai_judgement.evidence_score !== undefined || 
                     response.data.ai_judgement.delivery_score !== undefined)) {
             console.log('Transforming from flat format (speaker_name, *_score, feedback)...')
             const speakerId = response.data.ai_judgement.speaker_name || 'UNKNOWN'
             const logic = Number(response.data.ai_judgement.logic_score) || 0
             const evidence = Number(response.data.ai_judgement.evidence_score) || 0
             const delivery = Number(response.data.ai_judgement.delivery_score) || 0
             const total = logic + evidence + delivery
             
             // Handle feedback - could be object with logic/evidence/delivery keys, or a string
             let feedbackSummary = {}
             if (response.data.ai_judgement.feedback) {
               if (typeof response.data.ai_judgement.feedback === 'string') {
                 feedbackSummary[speakerId] = response.data.ai_judgement.feedback
               } else if (typeof response.data.ai_judgement.feedback === 'object') {
                 // Category-based feedback
                 const feedbackParts = []
                 if (response.data.ai_judgement.feedback.logic) {
                   feedbackParts.push(`Logic: ${response.data.ai_judgement.feedback.logic}`)
                 }
                 if (response.data.ai_judgement.feedback.evidence) {
                   feedbackParts.push(`Evidence: ${response.data.ai_judgement.feedback.evidence}`)
                 }
                 if (response.data.ai_judgement.feedback.delivery) {
                   feedbackParts.push(`Delivery: ${response.data.ai_judgement.feedback.delivery}`)
                 }
                 feedbackSummary[speakerId] = feedbackParts.join('\n\n')
               }
             }
             
             response.data.ai_judgement = {
               scores: {
                 [speakerId]: {
                   Logic_Coherence: logic,
                   Evidence_Facts: evidence,
                   Delivery_Clarity: delivery,
                   Total_Score: total
                 }
               },
               overall_winner: speakerId,
               feedback_summary: feedbackSummary
             }
             console.log('Transformed AI Judgement (flat format):', JSON.stringify(response.data.ai_judgement, null, 2))
           }
           // Handle flat format FIRST: {speaker_name, logic_score, evidence_score, delivery_score, feedback: {logic, evidence, delivery}}
           else if (response.data.ai_judgement.speaker_name && 
                    (response.data.ai_judgement.logic_score !== undefined || 
                     response.data.ai_judgement.evidence_score !== undefined || 
                     response.data.ai_judgement.delivery_score !== undefined)) {
             console.log('Transforming from flat format (speaker_name, *_score, feedback)...')
             const speakerId = response.data.ai_judgement.speaker_name || 'UNKNOWN'
             const logic = Number(response.data.ai_judgement.logic_score) || 0
             const evidence = Number(response.data.ai_judgement.evidence_score) || 0
             const delivery = Number(response.data.ai_judgement.delivery_score) || 0
             const total = logic + evidence + delivery
             
             // Handle feedback - could be object with logic/evidence/delivery keys, or a string
             let feedbackSummary = {}
             if (response.data.ai_judgement.feedback) {
               if (typeof response.data.ai_judgement.feedback === 'string') {
                 feedbackSummary[speakerId] = response.data.ai_judgement.feedback
               } else if (typeof response.data.ai_judgement.feedback === 'object') {
                 // Category-based feedback
                 const feedbackParts = []
                 if (response.data.ai_judgement.feedback.logic) {
                   feedbackParts.push(`Logic: ${response.data.ai_judgement.feedback.logic}`)
                 }
                 if (response.data.ai_judgement.feedback.evidence) {
                   feedbackParts.push(`Evidence: ${response.data.ai_judgement.feedback.evidence}`)
                 }
                 if (response.data.ai_judgement.feedback.delivery) {
                   feedbackParts.push(`Delivery: ${response.data.ai_judgement.feedback.delivery}`)
                 }
                 feedbackSummary[speakerId] = feedbackParts.join('\n\n')
               }
             }
             
             response.data.ai_judgement = {
               scores: {
                 [speakerId]: {
                   Logic_Coherence: logic,
                   Evidence_Facts: evidence,
                   Delivery_Clarity: delivery,
                   Total_Score: total
                 }
               },
               overall_winner: speakerId,
               feedback_summary: feedbackSummary
             }
             console.log('Transformed AI Judgement (flat format):', JSON.stringify(response.data.ai_judgement, null, 2))
           }
           // If it's already in the correct format, keep it
           else if (response.data.ai_judgement.scores && response.data.ai_judgement.overall_winner) {
             console.log('AI Judgement already in correct format')
           }
          // Handle top-level format: {speaker, scores: {logic, evidence, delivery}, feedback}
          else if (response.data.ai_judgement.speaker && response.data.ai_judgement.scores && 
                   (response.data.ai_judgement.scores.logic !== undefined || 
                    response.data.ai_judgement.scores.evidence !== undefined || 
                    response.data.ai_judgement.scores.delivery !== undefined)) {
            console.log('Transforming from top-level format (speaker, scores, feedback)...')
            const speakerId = response.data.ai_judgement.speaker || 'UNKNOWN'
            const scoresObj = response.data.ai_judgement.scores
            const logic = Number(scoresObj.logic) || Number(scoresObj.logic_score) || Number(scoresObj.Logic_Coherence) || 0
            const evidence = Number(scoresObj.evidence) || Number(scoresObj.evidence_score) || Number(scoresObj.Evidence_Facts) || 0
            const delivery = Number(scoresObj.delivery) || Number(scoresObj.delivery_score) || Number(scoresObj.Delivery_Clarity) || 0
            const total = logic + evidence + delivery
            
            const feedback = response.data.ai_judgement.feedback || response.data.ai_judgement.feedback_summary || ''
            
            response.data.ai_judgement = {
              scores: {
                [speakerId]: {
                  Logic_Coherence: logic,
                  Evidence_Facts: evidence,
                  Delivery_Clarity: delivery,
                  Total_Score: total
                }
              },
              overall_winner: speakerId,
              feedback_summary: feedback ? { [speakerId]: feedback } : {}
            }
            console.log('Transformed AI Judgement (top-level format):', JSON.stringify(response.data.ai_judgement, null, 2))
          }
          // Handle flat format: {speaker_name, logic_score, evidence_score, delivery_score, feedback: {logic, evidence, delivery}}
          else if (response.data.ai_judgement.speaker_name && 
                   (response.data.ai_judgement.logic_score !== undefined || 
                    response.data.ai_judgement.evidence_score !== undefined || 
                    response.data.ai_judgement.delivery_score !== undefined)) {
            console.log('Transforming from flat format (speaker_name, *_score, feedback)...')
            const speakerId = response.data.ai_judgement.speaker_name || 'UNKNOWN'
            const logic = Number(response.data.ai_judgement.logic_score) || 0
            const evidence = Number(response.data.ai_judgement.evidence_score) || 0
            const delivery = Number(response.data.ai_judgement.delivery_score) || 0
            const total = logic + evidence + delivery
            
            // Handle feedback - could be object with logic/evidence/delivery keys, or a string
            let feedbackSummary = {}
            if (response.data.ai_judgement.feedback) {
              if (typeof response.data.ai_judgement.feedback === 'string') {
                feedbackSummary[speakerId] = response.data.ai_judgement.feedback
              } else if (typeof response.data.ai_judgement.feedback === 'object') {
                // Category-based feedback
                const feedbackParts = []
                if (response.data.ai_judgement.feedback.logic) {
                  feedbackParts.push(`Logic: ${response.data.ai_judgement.feedback.logic}`)
                }
                if (response.data.ai_judgement.feedback.evidence) {
                  feedbackParts.push(`Evidence: ${response.data.ai_judgement.feedback.evidence}`)
                }
                if (response.data.ai_judgement.feedback.delivery) {
                  feedbackParts.push(`Delivery: ${response.data.ai_judgement.feedback.delivery}`)
                }
                feedbackSummary[speakerId] = feedbackParts.join('\n\n')
              }
            }
            
            response.data.ai_judgement = {
              scores: {
                [speakerId]: {
                  Logic_Coherence: logic,
                  Evidence_Facts: evidence,
                  Delivery_Clarity: delivery,
                  Total_Score: total
                }
              },
              overall_winner: speakerId,
              feedback_summary: feedbackSummary
            }
            console.log('Transformed AI Judgement (flat format):', JSON.stringify(response.data.ai_judgement, null, 2))
          }
          // If structure is completely different, log it for debugging
          else {
            console.warn('AI Judgement has unexpected structure:', response.data.ai_judgement)
          }
        }
        
         // Final check: if scores object has wrong structure, fix it
         if (response.data.ai_judgement && response.data.ai_judgement.scores) {
           const scores = response.data.ai_judgement.scores
           
           // Check if scores has category-based structure: {logic, evidence, delivery} (no speaker keys)
           if (!scores.speaker && (scores.logic !== undefined || scores.evidence !== undefined || scores.delivery !== undefined)) {
             // Check if it's category-based (logic, evidence, delivery as keys) vs speaker-based
             const hasCategoryKeys = scores.logic !== undefined || scores.evidence !== undefined || scores.delivery !== undefined
             const hasSpeakerKeys = Object.keys(scores).some(k => k.toUpperCase().includes('SPEAKER') || k.includes('_00') || k.includes('_01'))
             
             if (hasCategoryKeys && !hasSpeakerKeys) {
               console.log('Fixing category-based scores structure...')
               // This is category-based format, need to convert to speaker-based
               const speakerId = response.data.ai_judgement.speaker || 'UNKNOWN'
               const logic = Number(scores.logic) || 0
               const evidence = Number(scores.evidence) || 0
               const delivery = Number(scores.delivery) || 0
               const total = logic + evidence + delivery
               
               response.data.ai_judgement.scores = {
                 [speakerId]: {
                   Logic_Coherence: logic,
                   Evidence_Facts: evidence,
                   Delivery_Clarity: delivery,
                   Total_Score: total
                 }
               }
               
               // Also transform feedback_summary if it's category-based
               if (response.data.ai_judgement.feedback_summary && 
                   typeof response.data.ai_judgement.feedback_summary === 'object' &&
                   (response.data.ai_judgement.feedback_summary.logic || 
                    response.data.ai_judgement.feedback_summary.evidence || 
                    response.data.ai_judgement.feedback_summary.delivery)) {
                 // Combine category feedbacks into a single feedback string
                 const feedbackParts = []
                 if (response.data.ai_judgement.feedback_summary.logic) {
                   feedbackParts.push(`Logic: ${response.data.ai_judgement.feedback_summary.logic}`)
                 }
                 if (response.data.ai_judgement.feedback_summary.evidence) {
                   feedbackParts.push(`Evidence: ${response.data.ai_judgement.feedback_summary.evidence}`)
                 }
                 if (response.data.ai_judgement.feedback_summary.delivery) {
                   feedbackParts.push(`Delivery: ${response.data.ai_judgement.feedback_summary.delivery}`)
                 }
                 response.data.ai_judgement.feedback_summary = {
                   [speakerId]: feedbackParts.join('\n\n')
                 }
               }
               
               if (!response.data.ai_judgement.overall_winner) {
                 response.data.ai_judgement.overall_winner = speakerId
               }
               console.log('Fixed category-based scores structure:', JSON.stringify(response.data.ai_judgement, null, 2))
             }
           }
           // Check if scores has the wrong structure (flat object with speaker, logic, evidence, delivery)
           else if (scores.speaker && (scores.logic !== undefined || scores.evidence !== undefined || scores.delivery !== undefined)) {
             console.log('Fixing incorrectly structured scores object...')
             const speakerId = scores.speaker || 'UNKNOWN'
             const logic = Number(scores.logic) || 0
             const evidence = Number(scores.evidence) || 0
             const delivery = Number(scores.delivery) || 0
             const total = logic + evidence + delivery
             
             response.data.ai_judgement.scores = {
               [speakerId]: {
                 Logic_Coherence: logic,
                 Evidence_Facts: evidence,
                 Delivery_Clarity: delivery,
                 Total_Score: total
               }
             }
             if (!response.data.ai_judgement.overall_winner) {
               response.data.ai_judgement.overall_winner = speakerId
             }
             console.log('Fixed scores structure:', JSON.stringify(response.data.ai_judgement, null, 2))
           }
         }
        
        // Check if ai_judgement has an error before setting results
        if (response.data.ai_judgement && response.data.ai_judgement.error) {
          setError(`AI Judgement Error: ${response.data.ai_judgement.error}`)
          // Still set results so user can see transcript, but scores will show as 0
        }
        
        // Check if response has a top-level error (pipeline error)
        if (response.data.error) {
          setError(`Pipeline Error: ${response.data.error}`)
          // Still set results if available
        }
        
        setResults(response.data)
      }
    } catch (err) {
      setError(err.response?.data?.error || err.message || 'Failed to process audio file')
    } finally {
      setIsProcessing(false)
    }
  }

  const handleDrop = (e) => {
    e.preventDefault()
    setIsDragOver(false)
    const file = e.dataTransfer.files[0]
    if (file && file.type.startsWith('audio/')) {
      handleFileUpload(file)
    } else {
      setError('Please upload an audio file')
    }
  }

  const handleDragOver = (e) => {
    e.preventDefault()
    setIsDragOver(true)
  }

  const handleDragLeave = (e) => {
    e.preventDefault()
    setIsDragOver(false)
  }

  const formatTime = (seconds) => {
    const mins = Math.floor(seconds / 60)
    const secs = Math.floor(seconds % 60)
    return `${mins}:${secs.toString().padStart(2, '0')}`
  }

  const getScoreColor = (score) => {
    if (score >= 8) return '#10b981' // green
    if (score >= 6) return '#3b82f6' // blue
    if (score >= 4) return '#f59e0b' // amber
    return '#ef4444' // red
  }

  const getTotalScore = (scores) => {
    if (!scores) return 0
    const speakerScores = Object.values(scores)
    if (speakerScores.length === 0) return 0
    const total = speakerScores.reduce((sum, s) => sum + (s.Total_Score || 0), 0)
    return Math.round(total / speakerScores.length)
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-indigo-50 via-blue-50 to-purple-50">
      <div className="container mx-auto px-4 py-8 max-w-7xl">
        {/* Header */}
        <div className="text-center mb-8">
          <h1 className="text-5xl font-bold text-indigo-900 mb-2">AI Debate Judge</h1>
          <p className="text-indigo-600 text-lg">Advanced AI-powered debate analysis and scoring</p>
        </div>

        {/* Mode Toggle */}
        <div className="flex justify-center mb-8">
          <div className="bg-white rounded-lg p-1 shadow-lg inline-flex">
            <button
              onClick={() => {
                setMode('upload')
                setResults(null)
                setError(null)
                setRecordedAudioBlob(null)
                if (isRecording) stopLiveRecording()
              }}
              className={`px-6 py-3 rounded-md font-semibold transition-all ${
                mode === 'upload'
                  ? 'bg-indigo-600 text-white shadow-md'
                  : 'text-gray-600 hover:text-indigo-600'
              }`}
            >
              <Upload className="inline-block mr-2 w-5 h-5" />
              File Upload
            </button>
            <button
              onClick={() => {
                setMode('live')
                setResults(null)
                setError(null)
                setRecordedAudioBlob(null)
                if (isRecording) stopLiveRecording()
              }}
              className={`px-6 py-3 rounded-md font-semibold transition-all ${
                mode === 'live'
                  ? 'bg-indigo-600 text-white shadow-md'
                  : 'text-gray-600 hover:text-indigo-600'
              }`}
            >
              <Mic className="inline-block mr-2 w-5 h-5" />
              Live Debate
            </button>
          </div>
        </div>

        {/* Error Display */}
        <AnimatePresence>
          {error && (
            <motion.div
              initial={{ opacity: 0, y: -20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              className="bg-red-50 border border-red-200 text-red-800 px-4 py-3 rounded-lg mb-6 flex items-center justify-between"
            >
              <span>{error}</span>
              <button onClick={() => setError(null)}>
                <X className="w-5 h-5" />
              </button>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Upload Mode */}
        {mode === 'upload' && (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="bg-white rounded-xl shadow-xl p-8 mb-8"
          >
            <div
              onDrop={handleDrop}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              className={`border-2 border-dashed rounded-lg p-12 text-center transition-colors ${
                isDragOver
                  ? 'border-indigo-500 bg-indigo-50'
                  : 'border-gray-300 hover:border-indigo-400'
              }`}
            >
              {isProcessing ? (
                <div className="flex flex-col items-center">
                  <Loader2 className="w-12 h-12 text-indigo-600 animate-spin mb-4" />
                  <p className="text-lg font-semibold text-gray-700">Processing audio...</p>
                  <p className="text-sm text-gray-500 mt-2">This may take a few moments</p>
                </div>
              ) : (
                <>
                  <Upload className="w-16 h-16 text-indigo-400 mx-auto mb-4" />
                  <p className="text-xl font-semibold text-gray-700 mb-2">
                    Drag and drop an audio file here
                  </p>
                  <p className="text-gray-500 mb-4">or</p>
                  <button
                    onClick={() => fileInputRef.current?.click()}
                    className="bg-indigo-600 text-white px-6 py-3 rounded-lg font-semibold hover:bg-indigo-700 transition-colors"
                  >
                    Browse Files
                  </button>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="audio/*"
                    className="hidden"
                    onChange={(e) => handleFileUpload(e.target.files[0])}
                  />
                </>
              )}
            </div>
          </motion.div>
        )}

        {/* Live Mode */}
        {mode === 'live' && (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="bg-white rounded-xl shadow-xl p-8 mb-8"
          >
            <div className="text-center mb-6">
              <h2 className="text-2xl font-bold text-gray-800 mb-4">Live Transcription</h2>
              {!isRecording ? (
                <button
                  onClick={startLiveRecording}
                  className="bg-indigo-600 text-white px-8 py-4 rounded-full font-semibold hover:bg-indigo-700 transition-all shadow-lg hover:shadow-xl flex items-center mx-auto"
                >
                  <Mic className="w-6 h-6 mr-2" />
                  Start Recording
                </button>
              ) : (
                <button
                  onClick={stopLiveRecording}
                  className="bg-red-600 text-white px-8 py-4 rounded-full font-semibold hover:bg-red-700 transition-all shadow-lg hover:shadow-xl flex items-center mx-auto"
                >
                  <Square className="w-6 h-6 mr-2" />
                  Stop Recording
                </button>
              )}
            </div>

            {/* Live Transcript Display */}
            {liveTranscript.length > 0 && (
              <div className="mt-6 bg-gray-50 rounded-lg p-4 max-h-64 overflow-y-auto">
                <h3 className="text-sm font-semibold text-gray-600 mb-2">Live Transcript:</h3>
                <div className="space-y-2">
                  {liveTranscript.map((item, idx) => (
                    <div key={idx} className="text-sm">
                      <span className="font-semibold text-indigo-600">{item.speaker}:</span>{' '}
                      <span className="text-gray-700">{item.text}</span>
                      <span className="text-gray-400 text-xs ml-2">
                        ({formatTime(item.start_time)})
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Analyze Button - Show after recording stops */}
            {!isRecording && recordedAudioBlob && (
              <div className="mt-6 text-center">
                {isProcessing ? (
                  <div className="flex flex-col items-center">
                    <Loader2 className="w-8 h-8 text-indigo-600 animate-spin mb-2" />
                    <p className="text-sm text-gray-600">Analyzing debate...</p>
                  </div>
                ) : (
                  <button
                    onClick={analyzeLiveRecording}
                    className="bg-gradient-to-r from-indigo-600 to-purple-600 text-white px-8 py-3 rounded-lg font-semibold hover:from-indigo-700 hover:to-purple-700 transition-all shadow-lg hover:shadow-xl flex items-center mx-auto"
                  >
                    <Trophy className="w-5 h-5 mr-2" />
                    Analyze & Judge Debate
                  </button>
                )}
              </div>
            )}
          </motion.div>
        )}

        {/* Results Dashboard */}
        <AnimatePresence>
          {results && results.ai_judgement && !results.ai_judgement.error && (
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              className="space-y-6"
            >
              {/* Winner Banner */}
              {results.ai_judgement.overall_winner && (
                <div className="bg-gradient-to-r from-yellow-400 via-yellow-500 to-yellow-600 rounded-xl shadow-xl p-6 text-center">
                  <Trophy className="w-12 h-12 text-white mx-auto mb-2" />
                  <h2 className="text-3xl font-bold text-white mb-1">
                    Winner: {results.ai_judgement.overall_winner}
                  </h2>
                  <p className="text-yellow-100">
                    Processing time: {results.processing_time_seconds}s
                  </p>
                </div>
              )}

              {/* Scores Section */}
              {results.ai_judgement.scores && Object.keys(results.ai_judgement.scores).length > 0 && (
                <div className="bg-white rounded-xl shadow-xl p-8">
                  <h2 className="text-2xl font-bold text-gray-800 mb-6">Scores</h2>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                    {Object.entries(results.ai_judgement.scores).map(([speaker, scores]) => (
                      <div key={speaker} className="bg-gradient-to-br from-indigo-50 to-blue-50 rounded-lg p-6">
                        <h3 className="text-xl font-bold text-indigo-700 mb-6 text-center">{speaker}</h3>
                        <div className="grid grid-cols-2 gap-6">
                          {/* Logic Score */}
                          <div className="text-center">
                            <div className="w-28 h-28 mx-auto mb-2">
                              <CircularProgressbar
                                value={scores.Logic_Coherence || 0}
                                maxValue={10}
                                text={`${scores.Logic_Coherence || 0}/10`}
                                styles={buildStyles({
                                  pathColor: getScoreColor(scores.Logic_Coherence || 0),
                                  textColor: '#1f2937',
                                  trailColor: '#e5e7eb',
                                  textSize: '16px',
                                })}
                              />
                            </div>
                            <p className="text-sm font-semibold text-gray-700">Logic</p>
                          </div>

                          {/* Evidence Score */}
                          <div className="text-center">
                            <div className="w-28 h-28 mx-auto mb-2">
                              <CircularProgressbar
                                value={scores.Evidence_Facts || 0}
                                maxValue={10}
                                text={`${scores.Evidence_Facts || 0}/10`}
                                styles={buildStyles({
                                  pathColor: getScoreColor(scores.Evidence_Facts || 0),
                                  textColor: '#1f2937',
                                  trailColor: '#e5e7eb',
                                  textSize: '16px',
                                })}
                              />
                            </div>
                            <p className="text-sm font-semibold text-gray-700">Evidence</p>
                          </div>

                          {/* Delivery Score */}
                          <div className="text-center">
                            <div className="w-28 h-28 mx-auto mb-2">
                              <CircularProgressbar
                                value={scores.Delivery_Clarity || 0}
                                maxValue={10}
                                text={`${scores.Delivery_Clarity || 0}/10`}
                                styles={buildStyles({
                                  pathColor: getScoreColor(scores.Delivery_Clarity || 0),
                                  textColor: '#1f2937',
                                  trailColor: '#e5e7eb',
                                  textSize: '16px',
                                })}
                              />
                            </div>
                            <p className="text-sm font-semibold text-gray-700">Delivery</p>
                          </div>

                          {/* Total Score */}
                          <div className="text-center">
                            <div className="w-28 h-28 mx-auto mb-2">
                              <CircularProgressbar
                                value={scores.Total_Score || 0}
                                maxValue={30}
                                text={`${scores.Total_Score || 0}/30`}
                                styles={buildStyles({
                                  pathColor: getScoreColor((scores.Total_Score || 0) / 3),
                                  textColor: '#1f2937',
                                  trailColor: '#e5e7eb',
                                  textSize: '14px',
                                })}
                              />
                            </div>
                            <p className="text-sm font-semibold text-gray-700">Total</p>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Critique Section */}
              {results.ai_judgement.feedback_summary && Object.keys(results.ai_judgement.feedback_summary).length > 0 ? (
                <div className="bg-white rounded-xl shadow-xl p-8">
                  <h2 className="text-2xl font-bold text-gray-800 mb-6">Critique & Feedback</h2>
                  <div className="space-y-4">
                    {Object.entries(results.ai_judgement.feedback_summary).map(([speaker, feedback]) => (
                      <div key={speaker} className="bg-indigo-50 rounded-lg p-4 border-l-4 border-indigo-500">
                        <h3 className="font-semibold text-indigo-700 mb-2">{speaker}</h3>
                        <p className="text-gray-700 whitespace-pre-wrap">{feedback}</p>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="bg-yellow-50 border border-yellow-200 rounded-xl shadow-xl p-8">
                  <h2 className="text-2xl font-bold text-gray-800 mb-2">Critique & Feedback</h2>
                  <p className="text-yellow-800">
                    No feedback available. This may indicate the AI judge encountered an error or the pipeline failed before reaching the judge.
                  </p>
                  {results.ai_judgement?.error && (
                    <p className="text-red-600 mt-2 text-sm">
                      Error: {results.ai_judgement.error}
                    </p>
                  )}
                </div>
              )}

              {/* Transcript Section */}
              {results.segments && results.segments.length > 0 && (
                <div className="bg-white rounded-xl shadow-xl p-8">
                  <h2 className="text-2xl font-bold text-gray-800 mb-6">Full Transcript</h2>
                  <div className="bg-gray-50 rounded-lg p-4 max-h-96 overflow-y-auto">
                    <div className="space-y-3">
                      {results.segments.map((segment, idx) => (
                        <div key={idx} className="border-b border-gray-200 pb-3 last:border-0">
                          <div className="flex items-start justify-between mb-1">
                            <span className="font-semibold text-indigo-600">{segment.speaker}</span>
                            <span className="text-xs text-gray-500">
                              {formatTime(segment.start_time)} - {formatTime(segment.end_time)}
                            </span>
                          </div>
                          <p className="text-gray-700 text-sm">{segment.text}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {/* Debug: Show if ai_judgement exists but missing data */}
              {results.ai_judgement && !results.ai_judgement.error && 
               (!results.ai_judgement.scores || !results.ai_judgement.overall_winner) && (
                <div className="bg-yellow-50 border border-yellow-200 rounded-lg p-4">
                  <p className="text-yellow-800 text-sm">
                    <strong>Note:</strong> AI judgement received but missing some data. 
                    Check browser console for details.
                  </p>
                  <details className="mt-2">
                    <summary className="text-yellow-700 cursor-pointer text-xs">View raw data</summary>
                    <pre className="mt-2 text-xs bg-white p-2 rounded overflow-auto max-h-40">
                      {JSON.stringify(results.ai_judgement, null, 2)}
                    </pre>
                  </details>
                </div>
              )}
            </motion.div>
          )}
        </AnimatePresence>

        {/* Show message if results exist but no ai_judgement */}
        {results && !results.ai_judgement && (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="bg-yellow-50 border border-yellow-200 rounded-lg p-4"
          >
            <p className="text-yellow-800">
              <strong>Warning:</strong> Results received but AI judgement data is missing. 
              The backend may not have completed the judging process.
            </p>
          </motion.div>
        )}
      </div>
    </div>
  )
}

export default App
