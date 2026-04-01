import React, { useCallback, useState } from 'react';
import { useDropzone } from 'react-dropzone';
import toast from 'react-hot-toast';
import { motion, AnimatePresence } from 'framer-motion';
import { useLexAIStore } from '../store';
import { uploadPDF } from '../hooks/useApi';

interface Props {
  onClose: () => void;
}

export default function PDFUpload({ onClose }: Props) {
  const { setCaseInput } = useLexAIStore();
  const [uploading, setUploading] = useState(false);
  const [file, setFile] = useState<File | null>(null);

  const onDrop = useCallback(async (acceptedFiles: File[]) => {
    const f = acceptedFiles[0];
    if (!f) return;
    if (f.type !== 'application/pdf') {
      toast.error('Only PDF files are supported.');
      return;
    }
    if (f.size > 10 * 1024 * 1024) {
      toast.error('File too large. Maximum 10 MB.');
      return;
    }

    setFile(f);
    setUploading(true);
    const toastId = toast.loading('Extracting case details from PDF…');

    try {
      const extracted = await uploadPDF(f);
      setCaseInput(extracted);
      toast.success('Case fields pre-filled from PDF.', { id: toastId });
      onClose();
    } catch {
      toast.error('PDF extraction failed. Please fill fields manually.', {
        id: toastId,
      });
    } finally {
      setUploading(false);
    }
  }, [setCaseInput, onClose]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'application/pdf': ['.pdf'] },
    maxFiles: 1,
    disabled: uploading,
  });

  return (
    <AnimatePresence>
      <motion.div
        initial={{ opacity: 0, height: 0 }}
        animate={{ opacity: 1, height: 'auto' }}
        exit={{ opacity: 0, height: 0 }}
        className="pdf-upload-wrapper"
      >
        <div
          {...getRootProps()}
          className={`dropzone ${isDragActive ? 'drag-active' : ''} ${uploading ? 'uploading' : ''}`}
        >
          <input {...getInputProps()} />
          {uploading ? (
            <div className="dropzone-content">
              <div className="upload-spinner" />
              <p>Extracting via PyMuPDF…</p>
            </div>
          ) : isDragActive ? (
            <div className="dropzone-content">
              <span className="drop-icon">📂</span>
              <p>Drop the PDF here</p>
            </div>
          ) : (
            <div className="dropzone-content">
              <span className="drop-icon">📄</span>
              <p>Drag & drop a case PDF, or <span className="link">browse</span></p>
              <small>Supports briefs, judgments, and filing documents · Max 10 MB</small>
              {file && <div className="file-name">✓ {file.name}</div>}
            </div>
          )}
        </div>
        <p className="pdf-disclaimer">
          🔒 Documents are encrypted in transit (TLS 1.3) and never used for model training.
        </p>
      </motion.div>
    </AnimatePresence>
  );
}
