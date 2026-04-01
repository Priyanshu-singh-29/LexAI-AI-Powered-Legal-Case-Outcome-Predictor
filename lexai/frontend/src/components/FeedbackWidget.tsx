import React, { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import toast from 'react-hot-toast';
import { submitFeedback } from '../hooks/useApi';

interface Props {
  caseId: string;
}

const STARS = [1, 2, 3, 4, 5];
const QUICK_TAGS = [
  'Prediction accurate',
  'Prediction inaccurate',
  'Strategy helpful',
  'Strategy too generic',
  'Wrong precedents',
  'Great precedents',
];

export default function FeedbackWidget({ caseId }: Props) {
  const [rating, setRating] = useState(0);
  const [hovered, setHovered] = useState(0);
  const [comments, setComments] = useState('');
  const [selectedTags, setSelectedTags] = useState<string[]>([]);
  const [submitted, setSubmitted] = useState(false);
  const [submitting, setSubmitting] = useState(false);

  const toggleTag = (tag: string) =>
    setSelectedTags((prev) =>
      prev.includes(tag) ? prev.filter((t) => t !== tag) : [...prev, tag]
    );

  const handleSubmit = async () => {
    if (!rating) {
      toast.error('Please select a star rating.');
      return;
    }
    setSubmitting(true);
    try {
      const fullComment = [
        selectedTags.length ? `Tags: ${selectedTags.join(', ')}` : '',
        comments,
      ]
        .filter(Boolean)
        .join('\n');
      await submitFeedback(caseId, rating, fullComment);
      setSubmitted(true);
      toast.success('Thank you — your feedback improves the model.');
    } catch {
      toast.error('Failed to submit feedback.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="feedback-widget">
      <div className="section-tag">// Attorney Feedback · RLHF Signal</div>
      <h3 className="feedback-title">Rate This Analysis</h3>
      <p className="feedback-sub">
        Your ratings are used to retrain the model monthly. Takes 30 seconds.
      </p>

      <AnimatePresence mode="wait">
        {submitted ? (
          <motion.div
            key="success"
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            className="feedback-success"
          >
            <div className="success-icon">✦</div>
            <p>Feedback recorded. Model retraining uses your signal within 30 days.</p>
          </motion.div>
        ) : (
          <motion.div key="form" initial={{ opacity: 1 }} exit={{ opacity: 0 }}>
            {/* Stars */}
            <div className="star-row">
              {STARS.map((s) => (
                <button
                  key={s}
                  className={`star-btn ${s <= (hovered || rating) ? 'lit' : ''}`}
                  onMouseEnter={() => setHovered(s)}
                  onMouseLeave={() => setHovered(0)}
                  onClick={() => setRating(s)}
                >
                  ★
                </button>
              ))}
              {rating > 0 && (
                <span className="rating-label">
                  {['', 'Poor', 'Below average', 'Average', 'Good', 'Excellent'][rating]}
                </span>
              )}
            </div>

            {/* Quick tags */}
            <div className="quick-tags">
              {QUICK_TAGS.map((tag) => (
                <button
                  key={tag}
                  className={`quick-tag ${selectedTags.includes(tag) ? 'selected' : ''}`}
                  onClick={() => toggleTag(tag)}
                >
                  {tag}
                </button>
              ))}
            </div>

            {/* Comments */}
            <textarea
              className="feedback-textarea"
              rows={3}
              placeholder="Optional: Tell us what was right or wrong about this analysis…"
              value={comments}
              onChange={(e) => setComments(e.target.value)}
            />

            <button
              className="btn-submit-feedback"
              onClick={handleSubmit}
              disabled={submitting}
            >
              {submitting ? 'Submitting…' : 'Submit Feedback →'}
            </button>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
