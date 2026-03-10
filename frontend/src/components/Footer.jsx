import { motion } from 'framer-motion';
import { FaGithub, FaLinkedin, FaHeart } from 'react-icons/fa';
import DeepLearningLogo from '../assets/deep-learning.png';

const Footer = () => {
  const currentYear = new Date().getFullYear();

  return (
    <footer className="app-footer">
      <div className="container">
        <div className="footer-content">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5 }}
            className="footer-logo"
          >
            <div className="logo-icon">
              <img src={DeepLearningLogo} alt="Deep Learning Logo" width={32} height={32} />
            </div>
            <div className="logo-text">
              Salary<span>AI</span>
            </div>
          </motion.div>

          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 0.5, delay: 0.2 }}
            className="footer-links"
          >
            <a href="#" className="footer-link">Gizlilik Politikası</a>
            <a href="#" className="footer-link">Kullanım Şartları</a>
            <a href="#" className="footer-link">İletişim</a>
          </motion.div>

          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 0.5, delay: 0.3 }}
            className="social-links"
          >
            <a href="#" className="social-link" aria-label="GitHub">
              <FaGithub />
            </a>
            <a href="#" className="social-link" aria-label="LinkedIn">
              <FaLinkedin />
            </a>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.4 }}
            className="copyright"
          >
            <p>
              © {currentYear} SalaryAI. Tüm hakları saklıdır.
              <br />
            </p>
          </motion.div>
        </div>
      </div>
    </footer>
  );
};

export default Footer;