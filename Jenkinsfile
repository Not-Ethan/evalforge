pipeline {
    agent any

    stages {
        stage('Lint') {
            steps {
                sh 'ruff check evalforge/'
                sh 'black --check evalforge/'
            }
        }

        stage('Test') {
            steps {
                sh 'pytest tests/ -v --tb=short'
            }
        }

        stage('Docker Build') {
            steps {
                sh 'docker build -t evalforge:latest .'
            }
        }
    }

    post {
        failure {
            mail to: 'alerts@evalforge.local',
                 subject: "EvalForge build failed: ${env.JOB_NAME} #${env.BUILD_NUMBER}",
                 body: "See build logs at ${env.BUILD_URL}"
        }
    }
}
